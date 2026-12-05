"""Identity attention with the original value and output projections."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


def identity_attention(block: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """[group,token,channel] -> 同形状；保留原 QKV 布局中的 V 和输出映射。

    token 为时间轴时长度 T=8，为空间轴时长度 HW+1=197；group 随 GPU 分片
    动态变化。head 数由原层读取，channel/head 必须可整除。
    """
    if x.ndim != 3:
        raise ValueError("attention input must be [group,token,channel]")
    b, length, channel = x.shape
    heads = block.attn.num_heads
    if min(b, length, channel) < 1 or channel % heads:
        raise ValueError("invalid attention shape")
    # 与原 attention 完全相同的 QKV 生成和分头顺序：
    # [B,L,3C] -> [B,L,3H,C/H] -> [B,3H,L,C/H]。
    qkv = F.linear(x, weight=block.attn.in_proj_weight, bias=block.attn.in_proj_bias)
    qkv = qkv.view(b, length, heads * 3, -1).permute(0, 2, 1, 3)
    _, _, value = qkv.split([heads, heads, heads], dim=1)
    # A=I 时 I@V=V；保留逐 token 的 value，不把时间分支输出直接置零。
    # [B,H,L,C/H] -> [B,L,H,C/H] -> [B,L,C]。
    return block.attn.out_proj(value.permute(0, 2, 1, 3).flatten(-2))
