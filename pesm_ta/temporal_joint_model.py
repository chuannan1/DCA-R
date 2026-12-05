"""训练用时序干预与联合模型；复用官方 TaskAdapter 的编码和冻结范围。"""
from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator, Sequence
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from pesm.models.temporal_joint_trainable import TemporalJointReadout
from pesm_ta.model import build_model, ensure_official_importable
from pesm_ta.temporal_response_intervention import identity_attention


_TRAINABLE_CLASSES: dict[type, type] = {}


def _trainable_class(base: type) -> type:
    if base not in _TRAINABLE_CLASSES:
        class TrainableTemporalResponseBlock(base):
            def attention(self, x):
                # 时间长度=8，空间=197，task分组<=5，三种轴不会混淆。
                if x.shape[1] == self._tj_frames:
                    return identity_attention(self, x)
                return super().attention(x)
        _TRAINABLE_CLASSES[base] = TrainableTemporalResponseBlock
    return _TRAINABLE_CLASSES[base]


@contextmanager
def trainable_temporal_intervention(
    backbone: nn.Module, *, blocks: Sequence[int], frames: int = 8,
    spatial_tokens: int = 197, max_task_videos: int = 5,
) -> Iterator[None]:
    """仅在当前前向把时间 A 替换为 I；保持 train/eval 模式与梯度上下文。

    使用实例类型分派而非绑定主卡方法，DataParallel 副本各自读取本地参数。
    退出后恢复类型；autograd 保存的是实际执行的运算图，可在退出后反传。
    此作用域不用于 activation checkpoint 重计算，也不允许嵌套/并发改派。
    """
    root = backbone.module if isinstance(backbone, nn.DataParallel) else backbone
    if (frames != 8 or type(spatial_tokens) is not int or type(max_task_videos) is not int
            or not 1 <= max_task_videos < min(frames, spatial_tokens) or frames == spatial_tokens):
        raise ValueError("temporal/spatial/task axes must remain unambiguous")
    if getattr(root, "_tj_active", False) or getattr(root, "_tirm_intervention_active", False):
        raise RuntimeError("nested/concurrent temporal interventions are forbidden")
    if not hasattr(root, "transformer") or not hasattr(root.transformer, "resblocks"):
        raise ValueError("expected the official TaskAdapter backbone")
    if root.temporal_embedding.shape[:2] != (1, frames) or root.positional_embedding.shape[0] != spatial_tokens:
        raise ValueError("backbone frame/token shape differs from the joint protocol")
    selected = tuple(blocks)
    if (not selected or len(set(selected)) != len(selected)
            or any(type(i) is not int or not 0 <= i < len(root.transformer.resblocks) for i in selected)):
        raise ValueError("invalid temporal intervention blocks")
    targets = [root.transformer.resblocks[i] for i in selected]
    if any(type(b).__name__ != "ResidualAttentionBlock" or not b.use_adapter or hasattr(b, "_tj_frames") for b in targets):
        raise ValueError("only unmodified active TaskAdapter blocks are supported")

    def check_input(module, args):
        if (not args or args[0].ndim != 5 or not 1 <= args[0].shape[0] <= max_task_videos
                or args[0].shape[2] != frames):
            raise ValueError("preserve [video<=5,channel,8,height,width] shards")

    original_types = [type(b) for b in targets]
    changed = []
    handle = None
    root._tj_active = True
    try:
        handle = root.register_forward_pre_hook(check_input)
        for block in targets:
            block._tj_frames = frames
            changed.append(block)
            block.__class__ = _trainable_class(type(block))
        yield
    finally:
        if handle is not None:
            handle.remove()
        for block, original in zip(targets, original_types):
            if block in changed:
                block.__class__ = original
                delattr(block, "_tj_frames")
        delattr(root, "_tj_active")


class TemporalJointModel(nn.Module):
    def __init__(self, encoder: nn.Module, config: dict):
        super().__init__()
        self.encoder = encoder
        self.readout = TemporalJointReadout(config["readout"], config["transport"])
        self.intervention = dict(config["intervention"])

    def distribute_backbone(self, devices):
        self.encoder.distribute_backbone(devices)

    def forward(self, x, label, *, retain_feature_grads: bool = False):
        """原输入 [way*(shot+query)*8,C,H,W] -> 联合 [query,class]。

        两个视图均使用同一输入张量（同一组抽帧、裁剪）和同一组编码器参数。
        每个视图内部仍分别编码 support/query，不把两组视频拼成 task attention。
        """
        support, query, text = self.encoder.encode_episode_features(x, label)
        with trainable_temporal_intervention(self.encoder.feature, **self.intervention):
            temporal_support, temporal_query, _ = self.encoder.encode_episode_features(x, label)
        output = self.readout(support, query, temporal_support, temporal_query, text)
        if retain_feature_grads:
            # 仅服务器 smoke 观测：[S,T,D]/[Q,T,D] 叶间梯度；不改变分数或优化器。
            features = dict(support=support, query=query, temporal_support=temporal_support,
                            temporal_query=temporal_query)
            for value in features.values():
                if value.requires_grad:
                    value.retain_grad()
            output["features"] = features
        return output


def build_training_model(config: dict, clip_path: Path) -> TemporalJointModel:
    """原 TaskAdapter 构造器从同一个本地 CLIP 文件装载视觉权重和文本表。

    路径只在本进程构造作用域内替换，退出即恢复，不修改上游文件或环境变量。
    这也避免官方硬编码路径存在时视觉/文本误用两份不同的预训练权重。
    """
    ensure_official_importable()
    import clip
    import module_adapter

    original_load = clip.load
    def local_load(name, *args, **kwargs):
        if name != "ViT-B/16":
            raise ValueError(f"unexpected pretrained model: {name}")
        return original_load(str(clip_path), *args, **kwargs)

    protocol = config["protocol"]
    with patch.object(clip, "load", local_load), patch.object(module_adapter, "CLIP_VIT_B16_PATH", str(clip_path)):
        encoder = build_model(n_way=protocol["n_way"], n_shot=protocol["n_shot"],
                              n_query=protocol["n_query"], dataset=protocol["dataset"],
                              matcher="frame_uot", pesm_config=config["transport"])
    # 文本表原来是普通属性。转成 buffer 保存进本版 checkpoint，并随 model.to 移动。
    text = encoder.sem_embedding
    delattr(encoder, "sem_embedding")
    encoder.register_buffer("sem_embedding", text.detach())
    return TemporalJointModel(encoder, config)
