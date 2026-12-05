"""Verify downloadable weights, historical conversion and independent test data."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from dcar import engine
from dcar.checkpoint import (checkpoint_config, export_checkpoint, file_hash,
                             load_inference_checkpoint, load_inference_state, portable_state)
from dcar.config import ROOT, build_parser, resolve
from dcar.data import inspect_data, json_hash
from test_pipeline import TinyEncoder
from test_public import tiny_dataset


class TinyPortableEncoder(TinyEncoder):
    def __init__(self, config):
        super().__init__(config)
        self.encoder = nn.Module()
        self.encoder.register_buffer("sem_embedding", self.text.clone())
        self.encoder.feature = nn.Linear(1, 1, bias=False)


class DownloadedCheckpointTests(unittest.TestCase):
    def test_cli_checkpoint_seed_and_phase_rules(self):
        common = ["--config", str(ROOT / "configs/1shot/ssv2_cmn_e20_n1000_l6.json"),
                  "--checkpoint", "downloaded.pt"]
        args = build_parser().parse_args(common + ["--phase", "test", "--test-seed", "123"])
        resolve(args)
        self.assertIsNone(args.seed)
        self.assertEqual(args.test_seed, 123)
        for options in (["--phase", "train"], ["--phase", "smoke"],
                        ["--phase", "test", "--seed", "42"], ["--phase", "test", "--checkpoint-sha256", "bad"]):
            with self.subTest(options=options), self.assertRaises(ValueError):
                resolve(build_parser().parse_args(common + options))

    def test_export_and_test_on_new_machine_with_test_split_only(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            args, config = tiny_dataset(temporary)
            config["protocol"]["image_size"] = 16
            args.seed = 99
            texts, data = inspect_data(args, config)
            with patch.object(engine, "build_model", side_effect=lambda config, *_: TinyPortableEncoder(config)):
                engine.train(args, config, texts, data, "fixture-clip", torch.device("cpu"))
                args.phase = "test"
                baseline = engine.test(args, config, texts, data, "fixture-clip", torch.device("cpu"))
                source_predictions = next((args.run_dir / "test").glob("*/predictions.jsonl")).read_bytes()
                source = args.run_dir / "best.pt"
                output = Path(temporary) / "download" / "model.pt"
                report = export_checkpoint(source, config, texts, output)
                self.assertEqual(report["training"]["seed"], 99)
                saved = torch.load(output, map_location="cpu", weights_only=True)
                self.assertNotIn("optimizer", saved)
                self.assertNotIn("rng", saved)
                self.assertNotIn("paths", saved)
                self.assertNotIn(str(Path(temporary)), output.with_suffix(".pt.json").read_text())
                with self.assertRaises(FileExistsError):
                    export_checkpoint(source, config, texts, output)
                # 只拷贝 test.txt 及其帧目录；新输出根没有 run.json/train-complete.json。
                relocated = Path(temporary) / "reader dataset"
                (relocated / "annotations").mkdir(parents=True)
                shutil.copyfile(args.annotations_root / "test.txt", relocated / "annotations/test.txt")
                for row in texts["classes"]:
                    if row["split"] == "test":
                        shutil.copytree(args.data_root / f"frames/action {row['label']}", relocated / f"frames/action {row['label']}")
                args.data_root, args.annotations_root = relocated, relocated / "annotations"
                args.checkpoint, args.checkpoint_sha256, args.seed = output, report["checkpoint_sha256"], None
                args.output_dir = Path(temporary) / "reader outputs"
                _, test_data = inspect_data(args, config, splits=("test",))
                self.assertEqual(list(test_data["binding"]["splits"]), ["test"])
                external = engine.test(args, config, texts, test_data, "fixture-clip", torch.device("cpu"))
                self.assertEqual(external["results"], baseline["results"])
                self.assertEqual(external["declaration"]["binding"]["training_seed"], 99)
                self.assertEqual(external["declaration"]["binding"]["checkpoint_sha256"], report["checkpoint_sha256"])
                self.assertEqual(source_predictions, next((args.run_dir / "test").glob("*/predictions.jsonl")).read_bytes())
                self.assertFalse((args.run_dir / "run.json").exists())
                # 覆盖完整入口的 test-only 分支；CUDA 调度仅替换为 CPU，真实推理与采样照常执行。
                args.clip_path = Path(temporary) / "fixture-clip.pt"
                args.clip_path.write_bytes(b"fixture only")
                real_hash, real_test = engine.file_hash, engine.test
                def execute_on_cpu(a, c, t, d, h, device):
                    # 入口卡数检查已覆盖；CPU DataLoader 不应尝试分配 CUDA pinned memory。
                    with patch.object(torch.cuda, "is_available", return_value=False):
                        return real_test(a, c, t, d, h, torch.device("cpu"))
                with patch.object(engine, "verify_taskadapter"), patch.object(engine, "environment", return_value={"fixture": "cpu"}), \
                     patch.object(torch.cuda, "is_available", return_value=True), patch.object(torch.cuda, "device_count", return_value=3), \
                     patch.object(engine, "file_hash", side_effect=lambda path: "fixture-clip" if path == args.clip_path else real_hash(path)), \
                     patch.object(engine, "test", side_effect=execute_on_cpu) as dispatch:
                    routed = engine.execute(args, config)
                    self.assertEqual(routed["results"], baseline["results"])
                    dispatch.assert_called_once()
                self.assertEqual(len(list((args.run_dir / "test").glob("*/results.json"))), 2)
                # 所有不匹配均应在建立 test loader 前失败。
                wrong_configs = []
                for section, key, value in (("protocol", "n_shot", 5), ("training", "epochs", 20),
                                            ("model", "visual_adapter_layers", 2), ("readout", "beta", [0.0, 0.0])):
                    changed = copy.deepcopy(config)
                    changed[section][key] = value
                    wrong_configs.append(changed)
                with patch.object(engine, "make_loader") as loader:
                    for changed in wrong_configs:
                        with self.assertRaisesRegex(ValueError, "config"):
                            engine.test(args, changed, texts, test_data, "fixture-clip", torch.device("cpu"))
                    with self.assertRaisesRegex(ValueError, "CLIP"):
                        engine.test(args, config, texts, test_data, "wrong-clip", torch.device("cpu"))
                    changed_texts = copy.deepcopy(texts)
                    changed_texts["classes"][0]["name"] = "wrong action"
                    with self.assertRaisesRegex(ValueError, "mapping"):
                        engine.test(args, config, changed_texts, test_data, "fixture-clip", torch.device("cpu"))
                    args.checkpoint_sha256 = "0" * 64
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        engine.test(args, config, texts, test_data, "fixture-clip", torch.device("cpu"))
                    loader.assert_not_called()

    def test_historical_conversion_preserves_weights_seed_and_best_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            args, config = tiny_dataset(temporary)
            texts, _ = inspect_data(args, config)
            config["training"]["epochs"] = 2
            model = TinyPortableEncoder(config)
            state = {name.replace("encoder.feature.", "encoder.feature.module."): value
                     for name, value in model.state_dict().items()}
            legacy_config = {key: copy.deepcopy(config[key]) for key in ("protocol", "training", "intervention", "readout", "transport")}
            legacy_config["readout"]["coefficient_policy"] = "historical metadata"
            run = dict(version="temporal-joint-e2e-v1", stage="full", seed=20260804, config=legacy_config,
                       config_sha256=json_hash(legacy_config), clip_sha256="fixture-clip", source_sha256="fixture-source",
                       private_path="/private/experiment", counts=dict(epochs=2, train=2, val=2),
                       annotations={split: dict(classes=[row["label"] for row in texts["classes"] if row["split"] == split])
                                    for split in ("train", "val", "test")})
            history = [dict(epoch=0, val_accuracy=80.0), dict(epoch=1, val_accuracy=80.0)]
            saved = dict(version=run["version"], run_sha256=json_hash(run), seed=run["seed"], stage="full",
                         epoch=0, best_epoch=0, history=history[:1], state=state, optimizer=dict(private_path="/private"))
            source = Path(temporary) / "best_model.tar"
            torch.save(saved, source)
            complete = dict(run_sha256=json_hash(run), seed=run["seed"], stage="full", history=history,
                            best_epoch=0, best_checkpoint_sha256=file_hash(source))
            run_path, complete_path = Path(temporary) / "run.json", Path(temporary) / "train-complete.json"
            run_path.write_text(json.dumps(run))
            complete_path.write_text(json.dumps(complete))
            output = Path(temporary) / "export.pt"
            metadata = export_checkpoint(source, config, texts, output, source_run=run_path)
            self.assertEqual((metadata["training"]["seed"], metadata["training"]["best_epoch"]), (20260804, 1))
            self.assertNotIn("private", output.with_suffix(".pt.json").read_text())
            loaded, _ = load_inference_checkpoint(output, config, texts, "fixture-clip")
            reloaded = TinyPortableEncoder(config)
            load_inference_state(reloaded, loaded["state"])
            for key, tensor in model.state_dict().items():
                torch.testing.assert_close(tensor, reloaded.state_dict()[key], rtol=0, atol=0)
            # later tied epochs, a different source run and a mismatched completion hash cannot be exported.
            complete["best_epoch"] = 1
            complete_path.write_text(json.dumps(complete))
            with self.assertRaisesRegex(ValueError, "best-val"):
                export_checkpoint(source, config, texts, Path(temporary) / "rejected.pt", source_run=run_path)
            complete["best_epoch"], complete["best_checkpoint_sha256"] = 0, "wrong"
            complete_path.write_text(json.dumps(complete))
            with self.assertRaisesRegex(ValueError, "hash"):
                export_checkpoint(source, config, texts, Path(temporary) / "rejected.pt", source_run=run_path)
            run["seed"] = 42
            run_path.write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError, "binding"):
                export_checkpoint(source, config, texts, Path(temporary) / "rejected.pt", source_run=run_path)

    def test_state_loading_rejects_missing_extra_or_changed_tensors(self):
        config = json.loads((ROOT / "configs/1shot/ssv2_cmn_e20_n1000_l6.json").read_text())
        model = TinyPortableEncoder(config)
        original = model.state_dict()
        for key in ("adapter_weight", "encoder.feature.weight"):
            state = dict(original)
            state.pop(key)
            with self.assertRaises(RuntimeError):
                load_inference_state(TinyPortableEncoder(config), state)
        state = dict(original, unexpected=torch.ones(1))
        with self.assertRaises(RuntimeError):
            load_inference_state(TinyPortableEncoder(config), state)
        state = dict(original)
        state["encoder.sem_embedding"] = state["encoder.sem_embedding"].flip(0)
        with self.assertRaisesRegex(ValueError, "embeddings"):
            load_inference_state(TinyPortableEncoder(config), state)
        state = dict(original)
        state["readout.beta"] = torch.zeros(2, dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "fixed"):
            load_inference_state(TinyPortableEncoder(config), state)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            portable_state({"encoder.feature.weight": torch.ones(1), "encoder.feature.module.weight": torch.ones(1)})
        with self.assertRaisesRegex(ValueError, "non-finite"):
            portable_state({"weight": torch.tensor(float("nan"))})

    def test_five_shot_modes_share_inference_definition(self):
        for path in (ROOT / "configs/5shot").glob("*_standard.json"):
            standard = json.loads(path.read_text())
            checkpoint = json.loads(path.with_name(path.name.replace("_standard", "_checkpoint")).read_text())
            self.assertEqual(checkpoint_config(standard), checkpoint_config(checkpoint))


if __name__ == "__main__":
    unittest.main()
