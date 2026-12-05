"""Exercise train/resume/test with a small CPU encoder and image fixture."""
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
from dcar.data import inspect_data
from pesm.models.temporal_joint_trainable import TemporalJointReadout
from test_public import tiny_dataset


class TinyEncoder(nn.Module):
    """提供实际可导张量以验证运行流程；不模拟完整 CLIP 的识别能力。"""
    def __init__(self, config):
        super().__init__()
        self.adapter_weight = nn.Parameter(torch.tensor(0.1))
        self.readout = TemporalJointReadout(config["readout"], config["transport"])
        self.register_buffer("text", torch.sin(torch.arange(60).reshape(15, 4).float() + 0.7))

    def forward(self, x, labels, retain_feature_grads=False):
        # 缩微测试：[video*frame,C,H,W] -> [class=5,support+query=2,frame=8,feature_dim=4]。
        mean = x.reshape(5, 2, 8, *x.shape[1:]).mean((3, 4, 5))
        feature = torch.stack((mean, mean.square(), torch.sin(mean), torch.ones_like(mean)), dim=-1)
        feature = feature + self.adapter_weight * torch.tensor([0.1, -0.3, 0.7, 0.2])
        controlled = feature + self.adapter_weight * torch.sin(torch.arange(32).reshape(1, 1, 8, 4).float())
        support, query, temporal_support, temporal_query = feature[:, 0], feature[:, 1], controlled[:, 0], controlled[:, 1]
        return self.readout(support, query, temporal_support, temporal_query, self.text[labels[:, 0]])


class PipelineTests(unittest.TestCase):
    def test_epoch_boundary_resume_matches_uninterrupted_training(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            args, config = tiny_dataset(temporary)
            config["protocol"]["image_size"] = 16
            config["training"]["epochs"] = 2
            texts, data = inspect_data(args, config)
            with patch.object(engine, "build_model", side_effect=lambda config, *_: TinyEncoder(config)):
                engine.train(args, config, texts, data, "fixture-clip", torch.device("cpu"))
                reference = torch.load(args.run_dir / "last.pt", map_location="cpu", weights_only=False)
                args.run_dir = args.run_dir.with_name("interrupted-seed42")
                original_evaluate = engine.evaluate
                calls = 0

                def interrupt_second_validation(*values, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise RuntimeError("simulated interruption before epoch commit")
                    return original_evaluate(*values, **kwargs)

                with patch.object(engine, "evaluate", side_effect=interrupt_second_validation):
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        engine.train(args, config, texts, data, "fixture-clip", torch.device("cpu"))
                args.resume = True
                engine.train(args, config, texts, data, "fixture-clip", torch.device("cpu"))
                resumed = torch.load(args.run_dir / "last.pt", map_location="cpu", weights_only=False)
                self.assertEqual(reference["best_epoch"], resumed["best_epoch"])
                for name, tensor in reference["state"].items():
                    torch.testing.assert_close(tensor, resumed["state"][name], rtol=0, atol=0)
                for before, after in zip(reference["history"], resumed["history"]):
                    self.assertEqual(before["train"], after["train"])
                    self.assertEqual(before["val"], after["val"])

    def test_checkpoint_relocation_and_direct_test(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            args, config = tiny_dataset(temporary)
            config["protocol"]["image_size"] = 16
            texts, data = inspect_data(args, config)
            with patch.object(engine, "build_model", side_effect=lambda config, *_: TinyEncoder(config)):
                complete = engine.train(args, config, texts, data, "fixture-clip", torch.device("cpu"))
                self.assertEqual(complete["completed_epochs"], 1)
                with self.assertRaises(FileExistsError):
                    engine.train(args, config, texts, data, "fixture-clip", torch.device("cpu"))
                args.resume = True
                resumed = engine.train(args, config, texts, data, "fixture-clip", torch.device("cpu"))
                self.assertEqual(complete, resumed)
                args.resume = False
                relocated = Path(temporary) / "relocated dataset"
                shutil.copytree(args.data_root, relocated)
                args.data_root, args.annotations_root = relocated, relocated / "annotations"
                moved_texts, moved_data = inspect_data(args, config)
                self.assertEqual(data, moved_data)
                args.phase = "test"
                real_loader = engine.make_loader

                def assert_declared_before_loader(*loader_args, **loader_kwargs):
                    protocols = list((args.run_dir / "test").glob("*/protocol.json"))
                    self.assertEqual(len(protocols), 1)
                    self.assertEqual(json.loads(protocols[0].read_text())["primary_readout"], "fixed")
                    return real_loader(*loader_args, **loader_kwargs)

                with patch.object(engine, "make_loader", side_effect=assert_declared_before_loader):
                    report = engine.test(args, config, moved_texts, moved_data, "fixture-clip", torch.device("cpu"))
                self.assertEqual(set(report["results"]), {"fixed"})
                self.assertEqual(report["results"]["fixed"]["queries"], 15)
                self.assertEqual(report["declaration"]["binding"]["checkpoint_sha256"], complete["best_checkpoint_sha256"])
                predictions = next((args.run_dir / "test").glob("*/predictions.jsonl"))
                rows = [json.loads(line) for line in predictions.read_text().splitlines()]
                self.assertEqual(len(rows), 3)
                correct = sum(sum(predicted == target for predicted, target in zip(row["predictions"]["fixed"], row["targets"])) for row in rows)
                self.assertEqual(report["results"]["fixed"]["correct"], correct)
                self.assertAlmostEqual(report["results"]["fixed"]["accuracy"], correct / 15 * 100)
                # 相同测试 seed 应重放相同任务和预测，且另存 attempt，不覆盖首轮结果。
                engine.test(args, config, moved_texts, moved_data, "fixture-clip", torch.device("cpu"))
                attempts = sorted((args.run_dir / "test").glob("*/predictions.jsonl"))
                self.assertEqual(len(attempts), 2)
                self.assertEqual(attempts[0].read_bytes(), attempts[1].read_bytes())
                # 错误的 best 权重绑定必须在任何新 test loader 创建前被拒绝。
                completion = args.run_dir / "train-complete.json"
                altered = json.loads(completion.read_text())
                altered["best_checkpoint_sha256"] = "wrong-checkpoint"
                completion.write_text(json.dumps(altered))
                with patch.object(engine, "make_loader") as loader:
                    with self.assertRaisesRegex(ValueError, "checkpoint"):
                        engine.test(args, config, moved_texts, moved_data, "fixture-clip", torch.device("cpu"))
                    loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
