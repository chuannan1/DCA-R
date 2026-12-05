"""Configuration and command-line validation without GPU or data access."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("somethingcmn", "somethingotam", "ucf101", "kinetics", "hmdb51")


def seed_value(value):
    try:
        integer = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("seed must be an integer") from error
    if str(integer) != str(value) or not 0 <= integer < 2**32:
        raise argparse.ArgumentTypeError("seed must be in [0, 2**32 - 1]")
    return integer


def build_parser():
    parser = argparse.ArgumentParser(description="DCA-R: train and evaluate a 5-way action recognizer")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("preflight", "smoke", "train", "test"))
    parser.add_argument("--data-root", type=Path, help="root for relative frame-directory paths in annotation files")
    parser.add_argument("--annotations-root", type=Path, help="directory containing train.txt, val.txt and test.txt")
    parser.add_argument("--class-texts", type=Path, help="label-aligned class names; overrides the preset mapping")
    parser.add_argument("--clip-path", type=Path, default=Path.home() / ".cache/clip/ViT-B-16.pt")
    parser.add_argument("--checkpoint", type=Path, help="exported inference weights; test/preflight without a local training run")
    parser.add_argument("--checkpoint-sha256", help="optional published SHA-256 of --checkpoint")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--taskadapter-root", type=Path, default=ROOT / ".vendor/task_adapter")
    parser.add_argument("--seed", type=seed_value, help="training seed; presets default to 42; any uint32 value is accepted")
    parser.add_argument("--test-seed", type=seed_value, help="test episode seed; presets default to 42 independently of --seed")
    parser.add_argument("--devices", default="0,1,2", help="exactly three distinct physical CUDA indices, e.g. 2,4,6; mapped to logical devices 0,1,2")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true", help="resume training at the last completed epoch")
    parser.add_argument("--check-frames", action="store_true", help="preflight: verify every numbered frame exists")
    parser.add_argument("--dry-run", action="store_true", help="print resolved settings without importing torch or creating files")
    return parser


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate_config(config):
    if config.get("version") != "dcar-public-v2":
        raise ValueError("unsupported configuration version")
    protocol = config["protocol"]
    if protocol.get("dataset") not in DATASETS:
        raise ValueError("unsupported dataset")
    if any(protocol.get(key) != value for key, value in dict(n_way=5, n_query=1, frames=8, image_size=224, num_gpus=3).items()):
        raise ValueError("DCA-R presets require 5-way, 1 query, 8 frames, 224 pixels and 3 GPUs")
    if protocol["n_shot"] not in (1, 5):
        raise ValueError("n_shot must be 1 or 5")
    depth = config["model"]["visual_adapter_layers"]
    if type(depth) is not int or depth not in (2, 6):
        raise ValueError("the available presets use the final 2 or 6 Adapter layers")
    if config["intervention"] != dict(blocks=list(range(12 - depth, 12)), frames=8, spatial_tokens=197):
        raise ValueError("intervention layers must match the visual/task Adapter layers")
    memory = config["model"]["memory_mode"]
    allowed_memory = ("standard",) if protocol["n_shot"] == 1 else ("standard", "checkpoint")
    if memory not in allowed_memory:
        raise ValueError("1-shot uses standard activations; 5-shot supports standard or full-12-block checkpoint")
    training = config["training"]
    for key in ("epochs", "episodes_per_epoch", "val_episodes"):
        positive_int(training[key], f"training.{key}")
    for key in ("lr", "momentum", "weight_decay"):
        number = training[key]
        if type(number) not in (int, float) or not math.isfinite(number) or number < 0 or (key == "lr" and number == 0):
            raise ValueError(f"invalid training.{key}")
    if config["transport"].get("shot_aggregation") != "feature":
        raise ValueError("support prototypes must average raw features before normalization")
    for key in ("epsilon", "mass_relaxation", "drift_mu"):
        value = config["transport"][key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (key != "drift_mu" and value == 0):
            raise ValueError(f"invalid transport.{key}")
    iterations = config["transport"]["max_iter"]
    if type(iterations) is not int or not 1 <= iterations <= 30 or config["transport"]["order_iters"] not in (1, 2):
        raise ValueError("transport uses 1 to 30 Sinkhorn iterations and 1 or 2 outer iterations")
    for key in ("beta", "scale", "energy_ridge"):
        values = config["readout"][key]
        if len(values) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (key != "beta" and v == 0) for v in values):
            raise ValueError(f"invalid readout.{key}")
    if config["readout"]["branches"] != ["FRAME_DELTA", "TIRM"] or config["readout"]["logit_scale"] != 64:
        raise ValueError("readout branches or logit scale do not match DCA-R")
    positive_int(config["evaluation"]["episodes"], "evaluation.episodes")
    if config["evaluation"]["primary_readout"] != "fixed":
        raise ValueError("evaluation must use the fixed training readout")
    seed_value(config["evaluation"]["seed"])
    seed_value(config["reproducibility"]["default_training_seed"])
    for split in ("train", "val", "test"):
        positive_int(config["data"]["split_classes"][split], f"data.split_classes.{split}")
        if config["data"]["split_classes"][split] < protocol["n_way"]:
            raise ValueError("each split needs at least n_way classes")
    template = config["data"]["image_template"]
    try:
        first, second = template.format(1), template.format(2)
    except (ValueError, IndexError, KeyError) as error:
        raise ValueError("image_template must accept a positional integer") from error
    if first == second or any(Path(name).name != name or "\\" in name for name in (first, second)):
        raise ValueError("image_template must produce distinct basenames")
    return config


def resolve(args):
    args.config = args.config.resolve()
    config = validate_config(json.loads(args.config.read_text(encoding="utf-8")))
    if not config["name"] or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in config["name"]):
        raise ValueError("config.name must be a simple directory name")
    if args.checkpoint is not None:
        if args.phase not in ("test", "preflight"):
            raise ValueError("--checkpoint is supported for test and preflight only")
        if args.seed is not None:
            raise ValueError("omit --seed with --checkpoint: the weights retain their actual training seed; use --test-seed for sampling")
        args.checkpoint = args.checkpoint.resolve()
    else:
        args.seed = config["reproducibility"]["default_training_seed"] if args.seed is None else args.seed
    if args.checkpoint_sha256 is not None:
        args.checkpoint_sha256 = args.checkpoint_sha256.lower()
        if args.checkpoint is None or len(args.checkpoint_sha256) != 64 or any(c not in "0123456789abcdef" for c in args.checkpoint_sha256):
            raise ValueError("--checkpoint-sha256 requires --checkpoint and a 64-digit hexadecimal SHA-256")
    if args.test_seed is None:
        args.test_seed = config["evaluation"]["seed"]
    devices = [device.strip() for device in args.devices.split(",")]
    if len(devices) != 3 or any(not device.isascii() or not device.isdecimal() for device in devices):
        raise ValueError("--devices requires exactly three distinct nonnegative CUDA indices")
    indices = [int(device) for device in devices]
    if len(set(indices)) != 3:
        raise ValueError("--devices requires exactly three distinct nonnegative CUDA indices")
    args.devices = ",".join(str(index) for index in indices)
    if args.workers < 0:
        raise ValueError("--workers must be nonnegative")
    if args.resume and args.phase not in ("train", "smoke"):
        raise ValueError("--resume is supported for train and smoke")
    args.data_root = (args.data_root or ROOT / "data" / config["protocol"]["dataset"]).resolve()
    args.annotations_root = (args.annotations_root or args.data_root / "annotations").resolve()
    args.class_texts = (args.class_texts or args.config.parent / config["data"]["class_texts"]).resolve()
    args.clip_path, args.output_dir, args.taskadapter_root = args.clip_path.resolve(), args.output_dir.resolve(), args.taskadapter_root.resolve()
    suffix = "pretrained" if args.checkpoint is not None else f"{'smoke-' if args.phase == 'smoke' else ''}seed{args.seed}"
    args.run_dir = args.output_dir / config["name"] / suffix
    return config


def effective_training(config, phase):
    result = copy.deepcopy(config["training"])
    if phase == "smoke":
        result.update(epochs=1, episodes_per_epoch=20, val_episodes=20)
    return result


def describe(args, config):
    return dict(phase=args.phase, dataset=config["protocol"]["dataset"], shot=config["protocol"]["n_shot"],
                memory_mode=config["model"]["memory_mode"], training=effective_training(config, args.phase), seed=args.seed,
                test_seed=args.test_seed, devices=args.devices, workers=args.workers,
                data_root=str(args.data_root), annotations_root=str(args.annotations_root), class_texts=str(args.class_texts),
                clip_path=str(args.clip_path), run_dir=str(args.run_dir), primary_readout="fixed",
                checkpoint=str(args.checkpoint) if args.checkpoint is not None else None,
                training_seed_source="checkpoint" if args.checkpoint is not None else "command/config")
