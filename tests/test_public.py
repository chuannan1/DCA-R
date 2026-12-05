"""CPU checks for portable configuration, annotations and the main numeric head."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from dcar.config import ROOT, build_parser, resolve, validate_config
from dcar.data import inspect_data, make_loader, read_rows
from dcar.engine import setup_seed
from pesm.models.temporal_joint_trainable import TemporalJointReadout
from pesm_ta.temporal_joint_5shot_model import FiveShotJointReadout
from tools.convert_annotations import convert
from tools.summarize_results import summarize


def tiny_dataset(directory):
    """缩微数据只验证入口与采样，不能代表真实数据或真实 CLIP 骨干。"""
    root = Path(directory) / "dataset with spaces"
    annotations = root / "annotations"
    annotations.mkdir(parents=True)
    config = json.loads((ROOT / "configs/1shot/ssv2_cmn_e20_n1000_l6.json").read_text())
    config["name"] = "cpu_fixture"
    config["training"].update(epochs=1, episodes_per_epoch=2, val_episodes=2)
    config["evaluation"]["episodes"] = 3
    config["data"]["split_classes"] = dict(train=5, val=5, test=5)
    classes = []
    for split_index, split in enumerate(("train", "val", "test")):
        rows = []
        for offset in range(5):
            label = split_index * 5 + offset
            classes.append(dict(label=label, name=f"action {label}", split=split))
            for video in range(6):
                relative = Path("frames") / f"action {label}" / f"video {video}"
                folder = root / relative
                folder.mkdir(parents=True)
                for frame in range(1, 10):
                    pixels = np.empty((18, 20, 3), dtype=np.uint8)
                    pixels[:] = [(label * 11 + frame * 7) % 255, (video * 31 + frame * 3) % 255, (label * 17 + video) % 255]
                    Image.fromarray(pixels).save(folder / f"img_{frame:05d}.jpg")
                rows.append(f"{relative.as_posix()} 9 {label}")
        (annotations / f"{split}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    text_path = Path(directory) / "classes.json"
    text_path.write_text(json.dumps(dict(dataset="somethingcmn", prompt_prefix="a photo of action about ", classes=classes)), encoding="utf-8")
    config["data"]["class_texts"] = "classes.json"
    config_path = Path(directory) / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    args = build_parser().parse_args(["--config", str(config_path), "--phase", "train", "--data-root", str(root),
                                      "--output-dir", str(Path(directory) / "outputs"), "--workers", "0"])
    resolved = resolve(args)
    return args, resolved


class ConfigurationTests(unittest.TestCase):
    def test_all_presets_and_independent_seeds(self):
        paths = sorted((ROOT / "configs").glob("*shot/*.json"))
        self.assertEqual(len(paths), 15)
        for path in paths:
            with self.subTest(path=path.name):
                validate_config(json.loads(path.read_text()))
                defaults = build_parser().parse_args(["--config", str(path), "--phase", "train"])
                resolve(defaults)
                self.assertEqual((defaults.seed, defaults.test_seed), (42, 42))
                args = build_parser().parse_args(["--config", str(path), "--phase", "train", "--seed", "99",
                                                  "--test-seed", "123", "--data-root", "data with spaces"])
                resolve(args)
                self.assertEqual((args.seed, args.test_seed), (99, 123))
                self.assertIn("data with spaces", str(args.data_root))
                training_only = build_parser().parse_args(["--config", str(path), "--phase", "test", "--seed", "99"])
                resolve(training_only)
                self.assertEqual((training_only.seed, training_only.test_seed), (99, 42))

    def test_three_user_selected_gpus_are_required(self):
        path = ROOT / "configs/1shot/ssv2_cmn_e20_n1000_l6.json"
        for devices in ("0", "0,1", "0,1,2,3", "0,0,1", "0,00,1", "-1,0,1", "0,x,2"):
            with self.subTest(devices=devices):
                args = build_parser().parse_args(["--config", str(path), "--phase", "train", f"--devices={devices}"])
                with self.assertRaisesRegex(ValueError, "three"):
                    resolve(args)
        args = build_parser().parse_args(["--config", str(path), "--phase", "train", "--devices", "6, 2,04"])
        resolve(args)
        self.assertEqual(args.devices, "6,2,4")

    def test_five_shot_memory_modes_preserve_training_protocol(self):
        checkpoints = sorted((ROOT / "configs/5shot").glob("*_checkpoint.json"))
        self.assertEqual(len(checkpoints), 5)
        for path in checkpoints:
            with self.subTest(path=path.name):
                standard_path = path.with_name(path.name.replace("_checkpoint.json", "_standard.json"))
                runs, configs = [], []
                for preset in (path, standard_path):
                    args = build_parser().parse_args(["--config", str(preset), "--phase", "train"])
                    configs.append(resolve(args))
                    runs.append(args.run_dir)
                self.assertNotEqual(*runs)
                checkpoint, standard = configs
                self.assertEqual(checkpoint["model"].pop("memory_mode"), "checkpoint")
                self.assertEqual(standard["model"].pop("memory_mode"), "standard")
                checkpoint.pop("name")
                standard.pop("name")
                self.assertEqual(checkpoint, standard)
        hmdb = list((ROOT / "configs").glob("*shot/hmdb51_*.json"))
        self.assertEqual(len(hmdb), 3)
        for path in hmdb:
            config = json.loads(path.read_text())
            self.assertEqual((config["training"]["epochs"], config["training"]["episodes_per_epoch"],
                              config["model"]["visual_adapter_layers"]), (20, 200, 2))

    def test_path_converter_preserves_order_counts_and_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / "old"
            old.mkdir()
            for split in ("train", "val", "test"):
                (old / f"{split}.txt").write_text("Z:\\original data\\frames\\video b 15 3\nZ:\\original data\\frames\\video a 8 9\n")
            new = root / "new"
            convert(old, new, "Z:\\original data")
            self.assertEqual((new / "train.txt").read_text(), "frames/video b 15 3\nframes/video a 8 9\n")
            with self.assertRaises(FileExistsError):
                convert(old, new, "Z:\\original data")

    def test_duplicate_seed_summary_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            binding = dict(training_seed=42, config_sha256="a", data_fingerprint="b", source_sha256="c")
            report = dict(declaration=dict(binding=binding, episodes=10, primary_readout="fixed", test_seed=42),
                          results=dict(fixed=dict(accuracy=60.0)))
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                summarize([path, path])
            self.assertIsNone(summarize([path])["aggregate"]["fixed"]["sample_sd"])
            second = Path(temporary) / "second.json"
            report["declaration"]["binding"]["training_seed"] = 43
            report["results"]["fixed"]["accuracy"] = 80.0
            second.write_text(json.dumps(report))
            aggregate = summarize([path, second])["aggregate"]["fixed"]
            self.assertEqual(aggregate["mean"], 70.0)
            self.assertAlmostEqual(aggregate["sample_sd"], 200 ** 0.5)


class DataTests(unittest.TestCase):
    def test_portable_mapping_and_worker_sampling(self):
        with tempfile.TemporaryDirectory() as temporary:
            args, config = tiny_dataset(temporary)
            _, inspected = inspect_data(args, config, check_frames=True)
            self.assertEqual(inspected["binding"]["splits"]["train"]["videos"], 30)
            rows = read_rows(args.annotations_root / "train.txt", args.data_root)
            self.assertIn("action 0", rows[0][0])
            config["protocol"]["image_size"] = 16
            args.workers = 2
            setup_seed(123)
            first = list(make_loader(args, config, "val", 2, augment=False))
            setup_seed(123)
            second = list(make_loader(args, config, "val", 2, augment=False))
            for left, right in zip(first, second):
                self.assertEqual(tuple(left[0].shape), (5, 2, 8, 3, 16, 16))
                self.assertTrue(torch.equal(left[0], right[0]))
                self.assertTrue(torch.equal(left[1], right[1]))
                self.assertEqual(left[2]["video"], right[2]["video"])

    def test_wrong_split_mapping_and_missing_frames_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            args, config = tiny_dataset(temporary)
            path = args.data_root / "frames/action 0/video 0/img_00009.jpg"
            path.rename(path.with_name("missing.jpg"))
            with self.assertRaises(FileNotFoundError):
                inspect_data(args, config, check_frames=True)
            text = json.loads(args.class_texts.read_text())
            text["classes"][0]["split"], text["classes"][5]["split"] = "val", "train"
            args.class_texts.write_text(json.dumps(text))
            with self.assertRaisesRegex(ValueError, "labels"):
                inspect_data(args, config)


class NumericTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs/1shot/ssv2_cmn_e20_n1000_l6.json").read_text())
        torch.set_num_threads(1)

    def test_readout_gradients_reach_all_four_feature_branches(self):
        torch.manual_seed(123)
        features = [torch.randn(5, 8, 12, requires_grad=True) for _ in range(4)]
        text = torch.randn(5, 12)
        model = TemporalJointReadout(self.config["readout"], self.config["transport"])
        output = model(*features, text)
        self.assertEqual(tuple(output["plan"].shape), (5, 5, 8, 8))
        torch.testing.assert_close(output["plan"].sum((-1, -2)), torch.ones(5, 5))
        torch.nn.functional.cross_entropy(output["logits"], torch.arange(5)).backward()
        for feature in features:
            self.assertTrue(torch.isfinite(feature.grad).all())
            self.assertGreater(float(feature.grad.abs().sum()), 0)
        self.assertEqual(list(model.parameters()), [])

    def test_five_shot_uses_raw_feature_prototypes(self):
        torch.manual_seed(321)
        features = [torch.randn(count, 8, 12, requires_grad=True) for count in (25, 5, 25, 5)]
        text = torch.randn(5, 12)
        five = FiveShotJointReadout(self.config["readout"], self.config["transport"])
        one = TemporalJointReadout(self.config["readout"], self.config["transport"])
        output = five(*features, text)
        expected = one(features[0].reshape(5, 5, 8, 12).mean(1), features[1],
                       features[2].reshape(5, 5, 8, 12).mean(1), features[3], text)
        torch.testing.assert_close(output["scores"], expected["scores"], rtol=0, atol=0)
        output["logits"].square().sum().backward()
        self.assertTrue((features[0].grad.abs().sum((1, 2)) > 0).all())


if __name__ == "__main__":
    unittest.main()
