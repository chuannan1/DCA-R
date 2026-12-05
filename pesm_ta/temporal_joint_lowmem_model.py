"""保留参数名和三卡分组的逐块重计算；可选仅卸载检查点输入。"""
from __future__ import annotations

import copy
from contextlib import nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


MODES = ("checkpoint", "checkpoint-cpu")
_TRANSFORMERS: dict[type, type] = {}


def _transformer_class(base: type) -> type:
    if base not in _TRANSFORMERS:
        class CheckpointTransformer(base):
            def forward(self, x, num_frames):
                if not self.training or not torch.is_grad_enabled():
                    return super().forward(x, num_frames)
                for block in self.resblocks:
                    # 干预作用域退出后原 block 会恢复类型。浅拷贝固定此次前向的
                    # 类型/_tj_frames/training 状态，参数及子模块仍是本卡的同一对象。
                    # 不复制权重，不把方法绑定到主卡，也不在 backward 改共享类型。
                    replay = copy.copy(block)
                    # 非重入 checkpoint 内部接管层内 saved tensors；外层 save_on_cpu
                    # 只保存 InputSaver 的输入。必须放在 DataParallel worker 内部。
                    offload = (torch.autograd.graph.save_on_cpu(pin_memory=True)
                               if self._tj_memory_mode == "checkpoint-cpu" and x.is_cuda
                               else nullcontext())
                    with offload:
                        x = checkpoint(replay, x, num_frames, use_reentrant=False,
                                       preserve_rng_state=True)
                return x
        _TRANSFORMERS[base] = CheckpointTransformer
    return _TRANSFORMERS[base]


def enable_low_memory(backbone: nn.Module, mode: str) -> None:
    """模型构造后、DataParallel 分发前调用；eval 自动走原始实现。"""
    if mode not in MODES:
        raise ValueError(f"memory mode must be one of {MODES}")
    if isinstance(backbone, nn.DataParallel):
        raise ValueError("configure low-memory execution before DataParallel replication")
    if not hasattr(backbone, "transformer") or not hasattr(backbone.transformer, "resblocks"):
        raise ValueError("expected the TaskAdapter Transformer")
    transformer = backbone.transformer
    if hasattr(transformer, "_tj_memory_mode"):
        raise ValueError("low-memory execution is already configured")
    if getattr(backbone, "_tj_active", False):
        raise ValueError("cannot configure checkpointing inside a temporal intervention")
    transformer._tj_memory_mode = mode
    transformer.__class__ = _transformer_class(type(transformer))


def execution_settings(mode: str) -> dict:
    if mode not in MODES:
        raise ValueError(f"memory mode must be one of {MODES}")
    return dict(mode=mode, checkpoint_blocks=list(range(12)), use_reentrant=False,
                preserve_rng_state=True, offload="checkpoint_inputs" if mode == "checkpoint-cpu" else "none",
                compute_dtype="float32", eval_checkpoint=False, eval_offload=False,
                support_shards=[9, 9, 7], query_shards=[2, 2, 1])
