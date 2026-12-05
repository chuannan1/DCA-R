"""Portable inference weights and conversion of bound training checkpoints."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch

from dcar.config import seed_value
from dcar.data import json_hash

FORMAT = "dcar-inference-v1"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_config(config):
    """只保存公开数值设置；路径、默认 seed 和显存执行模式不决定推理权重。"""
    return copy.deepcopy(dict(protocol=config["protocol"],
                             model=dict(visual_adapter_layers=config["model"]["visual_adapter_layers"]),
                             training=config["training"], intervention=config["intervention"],
                             transport=config["transport"], readout=config["readout"],
                             data=dict(split_classes=config["data"]["split_classes"],
                                       image_template=config["data"]["image_template"])))


def portable_state(state):
    """移除视觉骨干 DataParallel 前缀；参数 shape 及 dtype 不变。

    在未分卡模型上严格加载后再建立三卡封装，不使用 strict=False 跳过参数。
    """
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint has no model state")
    result = {}
    for name, tensor in state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("model state must contain only named tensors")
        key = name.replace("encoder.feature.module.", "encoder.feature.", 1) if name.startswith("encoder.feature.module.") else name
        if key in result:
            raise ValueError(f"duplicate state key after removing DataParallel: {key}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"non-finite checkpoint tensor: {key}")
        result[key] = tensor.detach().cpu().contiguous()
    return result


def validate_state(state, config, texts):
    for name in ("beta", "scale", "energy_ridge"):
        tensor = state.get(f"readout.{name}")
        expected = torch.tensor(config["readout"][name], dtype=torch.float64)
        if tensor is None or tensor.dtype != expected.dtype or not torch.equal(tensor, expected):
            raise ValueError(f"checkpoint differs from fixed readout.{name}")
    text = state.get("encoder.sem_embedding")
    # 冻结文本表：[dataset_class,feature_dim]；行数必须对应全部全局 label。
    if text is None or text.ndim != 2 or text.shape[0] != len(texts["classes"]):
        raise ValueError("checkpoint text embedding does not match class mapping")


def legacy_config_matches(run, config, texts):
    """历史主线配置允许额外来源字段，但公开设置必须逐项对应。"""
    original = run["config"]
    for section in ("protocol", "training", "intervention", "transport", "readout"):
        if any(original.get(section, {}).get(key) != value for key, value in config[section].items()):
            raise ValueError(f"source run differs from selected config: {section}")
    depth = original.get("model", {}).get("visual_adapter_layers", len(original["intervention"]["blocks"]))
    if depth != config["model"]["visual_adapter_layers"]:
        raise ValueError("source Adapter depth differs from selected config")
    expected_counts = dict(epochs=config["training"]["epochs"], train=config["training"]["episodes_per_epoch"],
                           val=config["training"]["val_episodes"])
    if any(run.get("counts", {}).get(key) != value for key, value in expected_counts.items()):
        raise ValueError("source training budget differs from selected config")
    for split in ("train", "val", "test"):
        labels = [row["label"] for row in texts["classes"] if row["split"] == split]
        if run.get("annotations", {}).get(split, {}).get("classes") != labels:
            raise ValueError("source split labels differ from class mapping")
    if run.get("class_texts") is not None:
        recorded = run["class_texts"]
        if (recorded.get("prompt_prefix") != texts["prompt_prefix"]
                or [(row["label"], row["name"]) for row in recorded["classes"]]
                != [(row["label"], row["name"]) for row in texts["classes"]]):
            raise ValueError("source class names or prompt prefix differ")


def export_checkpoint(checkpoint_path, config, texts, output, *, source_run=None, source_complete=None):
    """由发布者在已有训练产物上执行；输入含 optimizer/RNG，只加载自己的训练文件。"""
    checkpoint_path, output = Path(checkpoint_path), Path(output)
    sidecar = output.with_suffix(output.suffix + ".json")
    if output.exists() or sidecar.exists():
        raise FileExistsError("export output or metadata already exists; choose a new filename")
    checkpoint_sha256 = file_hash(checkpoint_path)
    # 训练文件包含 numpy RNG 等对象；发布文件则仅含张量及普通 JSON 类型。
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "binding" in saved:
        binding = saved["binding"]
        if binding.get("stage") != "full" or checkpoint_config(binding["config"]) != checkpoint_config(config):
            raise ValueError("source is not a matching full training run")
        if binding["data"]["binding"]["class_texts_sha256"] != json_hash(texts):
            raise ValueError("source class mapping differs")
        complete_path = Path(source_complete) if source_complete else checkpoint_path.parent / "train-complete.json"
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        seed, epoch = binding["seed"], saved["epoch"]
        if (complete.get("stage") != "full" or complete.get("training_seed") != seed
                or complete.get("completed_epochs") != config["training"]["epochs"]
                or complete.get("best_epoch") != epoch + 1 or saved.get("best_epoch") != epoch
                or saved.get("best_accuracy") != complete.get("best_val_accuracy")):
            raise ValueError("source is not the completed run's selected best checkpoint")
        origin = dict(kind="public-training", run_sha256=json_hash(binding),
                      source_sha256=binding["source_sha256"])
        clip_sha256 = binding["clip_sha256"]
        val_accuracy = complete["best_val_accuracy"]
    else:
        if source_run is None:
            raise ValueError("historical checkpoints require --source-run run.json")
        run = json.loads(Path(source_run).read_text(encoding="utf-8"))
        complete_path = Path(source_complete) if source_complete else Path(source_run).parent / "train-complete.json"
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        run_hash = json_hash(run)
        if (run.get("stage") != "full" or saved.get("run_sha256") != run_hash
                or complete.get("run_sha256") != run_hash or saved.get("seed") != run["seed"]
                or complete.get("seed") != run["seed"] or saved.get("stage") != "full"
                or complete.get("stage") != "full" or saved.get("version") != run.get("version")
                or run.get("config_sha256") != json_hash(run["config"])):
            raise ValueError("historical checkpoint/run/completion binding differs")
        legacy_config_matches(run, config, texts)
        seed, epoch = run["seed"], saved["epoch"]
        history = complete["history"]
        if (len(history) != config["training"]["epochs"] or not history
                or epoch != max(range(len(history)), key=lambda i: history[i]["val_accuracy"])
                or saved.get("history") != history[:epoch + 1] or saved.get("best_epoch") != epoch
                or complete.get("best_epoch") != epoch):
            raise ValueError("historical checkpoint is not the completed run's earliest best-val model")
        origin = dict(kind="historical-training", run_sha256=run_hash, source_sha256=run["source_sha256"])
        clip_sha256 = run["clip_sha256"]
        val_accuracy = history[epoch]["val_accuracy"]
    if complete.get("best_checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("checkpoint hash differs from training completion record")
    if type(epoch) is not int or not 0 <= epoch < config["training"]["epochs"]:
        raise ValueError("invalid selected checkpoint epoch")
    seed_value(seed)
    state = portable_state(saved["state"])
    validate_state(state, config, texts)
    metadata = dict(format=FORMAT, config=checkpoint_config(config), class_texts=texts,
                    class_texts_sha256=json_hash(texts), clip_sha256=clip_sha256,
                    training=dict(seed=seed, best_epoch=epoch + 1, best_val_accuracy=val_accuracy,
                                  budget=copy.deepcopy(config["training"])),
                    origin=dict(origin, checkpoint_sha256=checkpoint_sha256))
    # 严格白名单元信息：不复制 run 的路径、环境、history、optimizer 或 RNG。
    json.dumps(metadata, ensure_ascii=False, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save(dict(metadata, state=state), stream)
    report = dict(metadata, checkpoint_sha256=file_hash(output), bytes=output.stat().st_size)
    with sidecar.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def load_inference_checkpoint(path, config, texts, clip_sha256, expected_sha256=None):
    checkpoint_sha256 = file_hash(path)
    if expected_sha256 is not None and checkpoint_sha256 != expected_sha256:
        raise ValueError("downloaded checkpoint SHA-256 differs from the published value")
    # 下载者只接收纯张量/元信息格式，不反序列化训练期 optimizer/RNG 对象。
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("format") != FORMAT:
        raise ValueError("use weights produced by tools/export_checkpoint.py")
    if saved.get("config") != checkpoint_config(config):
        raise ValueError("checkpoint dataset, shot, model, training budget or fixed readout differs from --config")
    if saved.get("class_texts") != texts or saved.get("class_texts_sha256") != json_hash(texts):
        raise ValueError("checkpoint class mapping differs from --class-texts")
    if saved.get("clip_sha256") != clip_sha256:
        raise ValueError("checkpoint expects a different pretrained CLIP file")
    seed_value(saved["training"]["seed"])
    epoch = saved["training"]["best_epoch"]
    if type(epoch) is not int or not 1 <= epoch <= config["training"]["epochs"]:
        raise ValueError("invalid checkpoint best epoch")
    saved["state"] = portable_state(saved["state"])
    validate_state(saved["state"], config, texts)
    return saved, checkpoint_sha256


def load_inference_state(model, state):
    # sem_embedding [dataset_class,512] 必须与当前 CLIP、类别行顺序及提示词一致。
    # 允许不同 CUDA/库版本的小量浮点差异；不接受仅改名后错配的全局 label。
    expected_text = model.encoder.sem_embedding.detach().cpu()
    actual_text = state["encoder.sem_embedding"]
    if actual_text.shape != expected_text.shape or not torch.allclose(actual_text.float(), expected_text.float(), rtol=1e-4, atol=1e-4):
        raise ValueError("checkpoint text embeddings differ from the configured CLIP prompts/class order")
    model.load_state_dict(state, strict=True)
    model.readout.assert_fixed_readout()
