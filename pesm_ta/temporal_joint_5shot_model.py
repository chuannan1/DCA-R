"""5-shot 联合模型：逐类原始特征均值，以及不混淆时间轴的三卡干预。"""
from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator, Sequence
from pathlib import Path

import torch
from torch import nn

from pesm.models.temporal_joint_trainable import TemporalJointReadout, _check_features
from pesm_ta.temporal_joint_model import build_training_model as build_one_shot_model
from pesm_ta.temporal_response_intervention import identity_attention


_FIVE_SHOT_CLASSES: dict[type, type] = {}
# 正式三卡：support=25 -> 9/9/7，query=5 -> 2/2/1。
# 25/5 仅供无 DataParallel 的 CPU 数值验证；各值均不等于时间长度8。
TASK_VIDEO_COUNTS = (1, 2, 5, 7, 9, 25)


def _intervened_class(base: type) -> type:
    if base not in _FIVE_SHOT_CLASSES:
        class FiveShotTemporalResponseBlock(base):
            def attention(self, x):
                # x: [batch,sequence,hidden_dim]；仅时间 sequence=8 使用 A=I。
                # 根节点 hook 已排除 task sequence=8；空间 sequence 单独核验。
                if x.shape[1] == self._tj_frames:
                    return identity_attention(self, x)
                return super().attention(x)
        _FIVE_SHOT_CLASSES[base] = FiveShotTemporalResponseBlock
    return _FIVE_SHOT_CLASSES[base]


@contextmanager
def five_shot_temporal_intervention(
    backbone: nn.Module, *, blocks: Sequence[int], frames: int = 8,
    spatial_tokens: int = 197,
) -> Iterator[None]:
    """只替换时间 A；保留训练模式、梯度及每个 DataParallel 副本的本地参数。"""
    root = backbone.module if isinstance(backbone, nn.DataParallel) else backbone
    if (frames != 8 or type(spatial_tokens) is not int or spatial_tokens <= 0
            or spatial_tokens == frames or spatial_tokens in TASK_VIDEO_COUNTS):
        raise ValueError("temporal/spatial/task axes must remain unambiguous")
    if getattr(root, "_tj_active", False) or getattr(root, "_tirm_intervention_active", False):
        raise RuntimeError("nested/concurrent temporal interventions are forbidden")
    if not hasattr(root, "transformer") or not hasattr(root.transformer, "resblocks"):
        raise ValueError("expected the official TaskAdapter backbone")
    if root.temporal_embedding.shape[:2] != (1, frames) or root.positional_embedding.shape[0] != spatial_tokens:
        raise ValueError("backbone frame/token shape differs from the five-shot protocol")
    selected = tuple(blocks)
    if (not selected or len(set(selected)) != len(selected)
            or any(type(i) is not int or not 0 <= i < len(root.transformer.resblocks) for i in selected)):
        raise ValueError("invalid temporal intervention blocks")
    targets = [root.transformer.resblocks[i] for i in selected]
    if any(type(b).__name__ != "ResidualAttentionBlock" or not b.use_adapter or hasattr(b, "_tj_frames")
           for b in targets):
        raise ValueError("only unmodified active TaskAdapter blocks are supported")

    def check_input(module, args):
        # 输入 [local_video,channel,frame,height,width]；local_video 由正式分片决定。
        # 不允许8个视频的 task 轴被误判成8帧时间轴，也不允许静默改成其他分片。
        if (not args or args[0].ndim != 5 or args[0].shape[0] not in TASK_VIDEO_COUNTS
                or args[0].shape[2] != frames):
            raise ValueError("five-shot shards require video counts 9/9/7 or 2/2/1; task axis cannot be 8")

    original_types = [type(b) for b in targets]
    changed, handle = [], None
    root._tj_active = True
    try:
        handle = root.register_forward_pre_hook(check_input)
        for block in targets:
            block._tj_frames = frames
            changed.append(block)
            block.__class__ = _intervened_class(type(block))
        yield
    finally:
        if handle is not None:
            handle.remove()
        for block, original in zip(targets, original_types):
            if block in changed:
                block.__class__ = original
                delattr(block, "_tj_frames")
        delattr(root, "_tj_active")


class FiveShotJointReadout(TemporalJointReadout):
    """沿用 feature 聚合：两视图各自先取原始 support 均值，再计算原联合读出。"""

    def forward(self, support, query, temporal_support, temporal_query, text):
        _check_features(support, query, temporal_support, temporal_query)
        if (support.shape[0] != 25 or query.shape[0] != 5
                or support.shape != temporal_support.shape or query.shape != temporal_query.shape):
            raise ValueError("5-way/5-shot/1-query requires 25 support and 5 query features per view")
        # 正式 frame=8、feature_dim=512；这里从运行时读取，便于真实缩微骨干验证。
        frames, feature_dim = support.shape[1:]
        with torch.autocast(device_type=support.device.type, enabled=False):
            # [class*shot=25,T,D] -> [class=5,shot=5,T,D] -> [class=5,T,D]。
            # 在 fp32 原始特征上求均值，不能先 normalize 再平均；每个 shot 均有梯度。
            prototype = support.float().reshape(5, 5, frames, feature_dim).mean(1)
            temporal_prototype = temporal_support.float().reshape(5, 5, frames, feature_dim).mean(1)
            # query 保持 [5,T,D]；原头在两个类原型上定义 FRAME_DELTA/TIRM，
            # 共用 factual 原型的 W 计划 [query=5,class=5,T,T]，输出 [5,5]。
            return super().forward(prototype, query.float(), temporal_prototype, temporal_query.float(), text)


class FiveShotTemporalJointModel(nn.Module):
    def __init__(self, encoder: nn.Module, config: dict):
        super().__init__()
        if (encoder.n_way, encoder.n_support, encoder.n_query) != (5, 5, 1):
            raise ValueError("encoder must use 5-way/5-shot/1-query")
        self.encoder = encoder
        self.readout = FiveShotJointReadout(config["readout"], config["transport"])
        self.intervention = dict(config["intervention"])

    def distribute_backbone(self, devices):
        if tuple(devices) != (0, 1, 2):
            raise ValueError("five-shot training requires logical CUDA devices 0,1,2")
        self.encoder.distribute_backbone(devices)

    def forward(self, x, label, *, retain_feature_grads: bool = False):
        """[240,channel,H,W] -> [query=5,class=5]，两次视图使用同一组实际输入。"""
        if x.ndim != 4 or x.shape[0] != 240 or label.shape != (5, 6):
            raise ValueError("episode must contain 5 classes x (5 support + 1 query) x 8 frames")
        if x.is_cuda and (not isinstance(self.encoder.feature, nn.DataParallel)
                          or self.encoder.feature.device_ids != [0, 1, 2]):
            raise ValueError("CUDA five-shot episodes require the registered three-GPU partition")
        # 每个视图分别编码 support [25,8,D]、query [5,8,D]，保留原 task attention 拓扑。
        support, query, text = self.encoder.encode_episode_features(x, label)
        with five_shot_temporal_intervention(self.encoder.feature, **self.intervention):
            temporal_support, temporal_query, _ = self.encoder.encode_episode_features(x, label)
        output = self.readout(support, query, temporal_support, temporal_query, text)
        if retain_feature_grads:
            features = dict(support=support, query=query, temporal_support=temporal_support,
                            temporal_query=temporal_query)
            for value in features.values():
                if value.requires_grad:
                    value.retain_grad()
            output["features"] = features
        return output


def build_training_model(config: dict, clip_path: Path) -> FiveShotTemporalJointModel:
    # 原构造器已支持 n_shot=5；复用 CLIP 装载、官方冻结范围、文本 buffer 注册。
    # 只取它的 encoder，未执行旧 1-shot 联合头；新头没有额外随机初始化或可训练参数。
    built = build_one_shot_model(config, clip_path)
    return FiveShotTemporalJointModel(built.encoder, config)
