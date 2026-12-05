"""Construct the shared normal/intervened encoder and fixed DCA-R readout."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from pesm_ta.model import configure_taskadapter, ensure_official_importable
from pesm_ta.temporal_joint_model import build_training_model as build_one_shot
from pesm_ta.temporal_joint_5shot_model import build_training_model as build_five_shot
from pesm_ta.temporal_joint_lowmem_model import enable_low_memory


def build_model(config: dict, clip_path: Path, class_texts: dict, taskadapter_root: Path):
    configure_taskadapter(taskadapter_root)
    ensure_official_importable()
    import models as official_models

    variable = {"somethingcmn": "smsm_cls", "somethingotam": "smsm_cls", "kinetics": "kinetics_cls",
                "ucf101": "ucf_cls", "hmdb51": "hmdb_cls"}[config["protocol"]["dataset"]]
    prompts = [class_texts["prompt_prefix"] + row["name"] for row in class_texts["classes"]]
    factory = official_models.clip_vit_base_patch16_adapter
    depth = config["model"]["visual_adapter_layers"]

    def configured_visual(*args, **kwargs):
        return factory(*args, **dict(kwargs, adapter_layers=depth))

    # 同时覆盖视觉权重路径和文本编码器路径的逻辑位于原 build_training_model。
    # prompt: [dataset_class,77] -> 冻结文本 [dataset_class,512]；label 顺序来自数据映射。
    with patch.object(official_models, variable, prompts), patch.object(official_models, "clip_vit_base_patch16_adapter", configured_visual):
        builder = build_one_shot if config["protocol"]["n_shot"] == 1 else build_five_shot
        model = builder(config, clip_path)
    if model.encoder.sem_embedding.shape != (len(prompts), 512):
        raise ValueError("unexpected CLIP text embedding shape")
    if config["model"]["memory_mode"] == "checkpoint":
        enable_low_memory(model.encoder.feature, "checkpoint")
    blocks = model.encoder.feature.transformer.resblocks
    active = [index for index, block in enumerate(blocks) if block.use_adapter]
    task_active = [index for index, block in enumerate(blocks) if block.use_task_adapter]
    if active != config["intervention"]["blocks"] or task_active != active:
        raise ValueError("visual/task adapter layers differ from the configured intervention")
    for name, parameter in model.named_parameters():
        expected = name.startswith("encoder.feature.") and ("adapter" in name or "temporal_embedding" in name)
        if parameter.requires_grad != expected:
            raise ValueError(f"unexpected trainable parameter: {name}")
    return model


def distribute_model(model: nn.Module, device: torch.device):
    if device.type == "cuda":
        model = model.to(device)
        model.distribute_backbone([0, 1, 2])
    return model
