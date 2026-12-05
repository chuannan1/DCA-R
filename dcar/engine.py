"""Training and fixed-readout evaluation for a portable DCA-R run."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from dcar.config import ROOT, effective_training
from dcar.checkpoint import load_inference_checkpoint, load_inference_state
from dcar.data import episode_identity, inspect_data, json_hash, make_loader
from dcar.model import build_model, distribute_model
from dcar.upstream import verify_taskadapter


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def atomic_save(path, value):
    temporary = path.with_name(path.name + f".pending-{os.getpid()}")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_copy(source, destination):
    temporary = destination.with_name(destination.name + f".pending-{os.getpid()}")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


@contextmanager
def run_lock(directory):
    """只锁当前 run；进程退出释放，不根据旧锁文件是否存在推断运行状态。"""
    with (directory / "process.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0, 2)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def capture_rng():
    return dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("resume requires the same number of logical CUDA devices")
        torch.cuda.set_rng_state_all(state["cuda"])


def environment():
    versions = {}
    for package in ("torchvision", "Pillow", "einops", "clip"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not_installed"
    return dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                dependencies=versions, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])


def source_hash():
    paths = [ROOT / "run.py", ROOT / "taskadapter.lock.json"]
    for package in ("dcar", "pesm", "pesm_ta"):
        paths.extend((ROOT / package).rglob("*.py"))
    return json_hash({path.relative_to(ROOT).as_posix(): file_hash(path) for path in sorted(paths)})


def frozen_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        if not value.requires_grad:
            tensor = value.detach().cpu().contiguous()
            digest.update(str((name, tuple(tensor.shape), tensor.dtype)).encode())
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def unpack_episode(batch, device, protocol):
    images, label = batch[:2]
    way, per_class = protocol["n_way"], protocol["n_shot"] + protocol["n_query"]
    expected = (way, per_class, protocol["frames"], 3, protocol["image_size"], protocol["image_size"])
    if tuple(images.shape) != expected or tuple(label.shape) != (way, per_class):
        raise ValueError("episode tensor shape differs from the configured protocol")
    if len(torch.unique(label[:, 0])) != way or not torch.equal(label, label[:, :1].expand_as(label)):
        raise ValueError("episode labels are not class-major")
    # [class, support+query, frame, channel, height, width] -> [video*frame,C,H,W]。
    # 静态 way=5/frame=8，per_class=2 或 6；目标为 episode 内的局部类别索引。
    inputs = images.to(device).reshape(way * per_class * protocol["frames"], 3, protocol["image_size"], protocol["image_size"])
    targets = torch.arange(way, device=device).repeat_interleave(protocol["n_query"])
    return inputs, label, targets


def metrics(correct, queries_per_episode):
    if not correct:
        raise ValueError("cannot summarize zero episodes")
    values = np.asarray(correct, dtype=np.float64) * 100.0 / queries_per_episode
    return dict(accuracy=float(values.mean()), correct=int(sum(correct)), queries=len(correct) * queries_per_episode,
                episodes=len(correct), episode_ci95=1.96 * float(values.std(ddof=0)) / math.sqrt(len(correct)))


@torch.no_grad()
def evaluate(model, loader, config, device, expected_episodes):
    model.eval()
    counts, losses = [], []
    for batch in loader:
        inputs, labels, targets = unpack_episode(batch, device, config["protocol"])
        output = model(inputs, labels)
        loss = F.cross_entropy(output["logits"], targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite validation loss")
        counts.append(int((output["scores"].argmax(-1) == targets).sum()))
        losses.append(float(loss))
    if len(counts) != expected_episodes:
        raise ValueError("incomplete validation episode sequence")
    return dict(metrics(counts, config["protocol"]["n_way"] * config["protocol"]["n_query"]), loss=float(np.mean(losses)))


def make_binding(args, config, data, clip_sha256):
    return dict(version=config["version"], config=config, seed=args.seed, stage="smoke" if args.phase == "smoke" else "full",
                workers=args.workers, data=data, clip_sha256=clip_sha256, source_sha256=source_hash(), environment=environment())


def train(args, config, texts, data, clip_sha256, device):
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(args.run_dir):
        binding = make_binding(args, config, data, clip_sha256)
        metadata_path = args.run_dir / "run.json"
        if metadata_path.exists():
            if not args.resume:
                raise FileExistsError(f"run already exists: {args.run_dir}; use --resume for the same training")
            if read_json(metadata_path)["binding"] != binding:
                raise ValueError("resume changed config, seed, data, source, workers, pretrained weights or environment")
        elif args.resume:
            raise FileNotFoundError("--resume requires an existing run.json and last.pt")
        else:
            write_json(metadata_path, dict(binding=binding, paths=dict(data_root=str(args.data_root), annotations_root=str(args.annotations_root),
                       class_texts=str(args.class_texts), clip_path=str(args.clip_path)), devices=args.devices))
        setup_seed(args.seed)
        model = distribute_model(build_model(config, args.clip_path, texts, args.taskadapter_root), device)
        initial_frozen = frozen_hash(model)
        training = effective_training(config, args.phase)
        optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=training["lr"],
                                    momentum=training["momentum"], weight_decay=training["weight_decay"])
        history, best_accuracy, best_epoch = [], -float("inf"), -1
        last_path, best_path = args.run_dir / "last.pt", args.run_dir / "best.pt"
        if args.resume:
            saved = torch.load(last_path, map_location="cpu", weights_only=False)
            if saved["binding"] != binding:
                raise ValueError("checkpoint does not belong to this run")
            model.load_state_dict(saved["state"], strict=True)
            model.readout.assert_fixed_readout()
            optimizer.load_state_dict(saved["optimizer"])
            history, best_accuracy, best_epoch = saved["history"], saved["best_accuracy"], saved["best_epoch"]
            if best_epoch == saved["epoch"]:
                atomic_copy(last_path, best_path)
            else:
                best = torch.load(best_path, map_location="cpu", weights_only=False)
                if best["binding"] != binding or best["epoch"] != best_epoch:
                    raise ValueError("selected best checkpoint is inconsistent with last.pt")
                del best
            restore_rng(saved["rng"])
            del saved
        train_loader = make_loader(args, config, "train", training["episodes_per_epoch"], augment=True)
        val_loader = make_loader(args, config, "val", training["val_episodes"], augment=False)
        for epoch in range(len(history), training["epochs"]):
            started = time.perf_counter()
            model.train()
            correct, losses = [], []
            response_gradient_seen = False
            optimizer.zero_grad()
            for index, batch in enumerate(train_loader):
                inputs, labels, targets = unpack_episode(batch, device, config["protocol"])
                observe = args.phase == "smoke"
                output = model(inputs, labels, retain_feature_grads=observe)
                loss = F.cross_entropy(output["logits"], targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite training loss")
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError("non-finite parameter gradient")
                if observe:
                    features = output["features"]
                    response_gradient_seen |= all(features[name].grad is not None and bool(features[name].grad.abs().sum() > 0)
                                                  for name in ("temporal_support", "temporal_query"))
                optimizer.step()
                optimizer.zero_grad()
                losses.append(float(loss.detach()))
                correct.append(int((output["scores"].detach().argmax(-1) == targets).sum()))
                if index < 3 or (index + 1) % 100 == 0:
                    print(f"epoch={epoch+1}/{training['epochs']} episode={index+1}/{training['episodes_per_epoch']} loss={losses[-1]:.6f}", flush=True)
            if len(losses) != training["episodes_per_epoch"]:
                raise ValueError("incomplete training epoch")
            if args.phase == "smoke" and not response_gradient_seen:
                raise RuntimeError("smoke did not observe gradients through both intervened feature branches")
            val = evaluate(model, val_loader, config, device, training["val_episodes"])
            # 严格 > 保留最早的并列最高 val 权重，test 不参与选择。
            if val["accuracy"] > best_accuracy:
                best_accuracy, best_epoch = val["accuracy"], epoch
            history.append(dict(epoch=epoch + 1, train=dict(metrics(correct, config["protocol"]["n_way"]), loss=float(np.mean(losses))),
                                val=val, seconds=time.perf_counter() - started))
            checkpoint = dict(binding=binding, epoch=epoch, history=history, best_epoch=best_epoch, best_accuracy=best_accuracy,
                              state=model.state_dict(), optimizer=optimizer.state_dict(), rng=capture_rng())
            # 先提交 last，再发布 best；中断在二者之间时 resume 可从 last 恢复 best。
            atomic_save(last_path, checkpoint)
            if best_epoch == epoch:
                atomic_copy(last_path, best_path)
            print(f"epoch={epoch+1} val={val['accuracy']:.4f}% best={best_accuracy:.4f}% epoch={best_epoch+1}", flush=True)
        model.readout.assert_fixed_readout()
        if frozen_hash(model) != initial_frozen:
            raise RuntimeError("frozen CLIP parameters changed")
        if binding["source_sha256"] != source_hash():
            raise RuntimeError("source code changed during training")
        complete = dict(best_epoch=best_epoch + 1, best_val_accuracy=best_accuracy, best_checkpoint_sha256=file_hash(best_path),
                        completed_epochs=len(history), stage=binding["stage"], training_seed=args.seed)
        complete_path = args.run_dir / "train-complete.json"
        if complete_path.exists():
            if read_json(complete_path) != complete:
                raise ValueError("existing training completion record differs")
        else:
            write_json(complete_path, complete)
        return complete


def load_best(args, config, texts, data, clip_sha256, device):
    complete = read_json(args.run_dir / "train-complete.json")
    checkpoint_path = args.run_dir / "best.pt"
    checkpoint_sha256 = file_hash(checkpoint_path)
    if complete["stage"] != "full" or complete["completed_epochs"] != config["training"]["epochs"]:
        raise ValueError("test requires a completed full training run")
    if checkpoint_sha256 != complete["best_checkpoint_sha256"]:
        raise ValueError("best checkpoint no longer matches its completion record")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    binding = saved["binding"]
    expected = dict(config=config, seed=args.seed, data=data, clip_sha256=clip_sha256, source_sha256=source_hash())
    if any(binding.get(key) != value for key, value in expected.items()):
        raise ValueError("config, seed, data, pretrained weights or source differ from this checkpoint")
    model = distribute_model(build_model(config, args.clip_path, texts, args.taskadapter_root), device)
    model.load_state_dict(saved["state"], strict=True)
    model.readout.assert_fixed_readout()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, dict(checkpoint_sha256=checkpoint_sha256, config_sha256=json_hash(config),
                       data_fingerprint=data["fingerprint"], source_sha256=source_hash(), training_seed=args.seed,
                       best_epoch=complete["best_epoch"])


def load_pretrained(args, config, texts, data, clip_sha256, device):
    saved, checkpoint_sha256 = load_inference_checkpoint(args.checkpoint, config, texts, clip_sha256,
                                                         args.checkpoint_sha256)
    model = build_model(config, args.clip_path, texts, args.taskadapter_root)
    # 先向未分卡模型严格加载，随后按既定三卡分组推理；所有参数保持原 shape。
    load_inference_state(model, saved["state"])
    model = distribute_model(model, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    args.run_dir = args.output_dir / config["name"] / f"pretrained-{checkpoint_sha256[:12]}"
    return model, dict(checkpoint_sha256=checkpoint_sha256, config_sha256=json_hash(config),
                       data_fingerprint=data["fingerprint"], source_sha256=source_hash(),
                       training_seed=saved["training"]["seed"], best_epoch=saved["training"]["best_epoch"],
                       checkpoint_format=saved["format"], training=saved["training"],
                       origin=saved["origin"], clip_sha256=clip_sha256,
                       class_texts_sha256=saved["class_texts_sha256"], data_splits=list(data["binding"]["splits"]))


def attempt_directory(parent, stem):
    parent.mkdir(parents=True, exist_ok=True)
    index = 0
    while True:
        path = parent / f"{stem}-attempt{index}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


@torch.no_grad()
def test(args, config, texts, data, clip_sha256, device):
    load = load_pretrained if args.checkpoint is not None else load_best
    model, binding = load(args, config, texts, data, clip_sha256, device)
    episodes = config["evaluation"]["episodes"]
    directory = attempt_directory(args.run_dir / "test", f"seed{args.test_seed}")
    declaration = dict(binding=binding, primary_readout="fixed",
                       test_seed=args.test_seed, episodes=episodes, workers=args.workers, environment=environment())
    # 在访问测试任务前绑定 best 权重及固定读出；测试沿用训练时的 beta/scale/ridge。
    write_json(directory / "protocol.json", declaration)
    setup_seed(args.test_seed)
    loader = make_loader(args, config, "test", episodes, augment=False)
    correct = []
    with (directory / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for index, batch in enumerate(loader):
            inputs, labels, targets = unpack_episode(batch, device, config["protocol"])
            output = model(inputs, labels)
            # scores [query=5,class=5] -> predicted [query=5]，直接使用模型联合评分。
            predicted = output["scores"].argmax(-1)
            correct.append(int((predicted == targets).sum()))
            identity = episode_identity(batch, config["protocol"], args.data_root)
            stream.write(json.dumps(dict(index=index, episode=identity, episode_sha256=json_hash(identity),
                           targets=targets.cpu().tolist(), predictions=dict(fixed=predicted.cpu().tolist())), ensure_ascii=False) + "\n")
            if (index + 1) % 100 == 0:
                print(f"test {index+1}/{episodes}: accuracy={metrics(correct, 5)['accuracy']:.4f}%", flush=True)
    if len(correct) != episodes:
        raise ValueError("incomplete test sequence")
    report = dict(declaration=declaration, results=dict(fixed=metrics(correct, config["protocol"]["n_way"])),
                  predictions_sha256=file_hash(directory / "predictions.jsonl"))
    write_json(directory / "results.json", report)
    print(json.dumps(dict(result_file=str(directory / "results.json"), results=report["results"]), indent=2), flush=True)
    return report


def execute(args, config):
    verify_taskadapter(args.taskadapter_root)
    if not args.clip_path.is_file():
        raise FileNotFoundError(f"CLIP ViT-B/16 weights are missing: {args.clip_path}")
    splits = ("test",) if args.checkpoint is not None else ("train", "val", "test")
    texts, data = inspect_data(args, config, check_frames=args.check_frames, splits=splits)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 3:
        raise RuntimeError("the publication protocol requires exactly three visible CUDA GPUs; use --dry-run for a configuration-only check")
    clip_sha256 = file_hash(args.clip_path)
    if args.phase == "preflight":
        checkpoint = None
        if args.checkpoint is not None:
            _, checkpoint = load_pretrained(args, config, texts, data, clip_sha256, torch.device("cuda:0"))
        print(json.dumps(dict(status="passed", data=data, environment=environment(),
                              clip_sha256=clip_sha256, checkpoint=checkpoint), indent=2))
        return
    device = torch.device("cuda:0")
    if args.phase in ("train", "smoke"):
        train(args, config, texts, data, clip_sha256, device)
    elif args.checkpoint is not None:
        # 独立权重测试只新建 attempt，不读取或写入训练目录。
        return test(args, config, texts, data, clip_sha256, device)
    else:
        if not args.run_dir.is_dir():
            raise FileNotFoundError(f"training run does not exist: {args.run_dir}")
        with run_lock(args.run_dir):
            test(args, config, texts, data, clip_sha256, device)
