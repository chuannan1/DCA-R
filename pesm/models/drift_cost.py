"""Gradient of the temporal drift variance penalty."""
from __future__ import annotations
import torch


def normalized_offsets(
    frames: int, *, device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """`d[i,j] = (i − j)/(T−1)`，**带符号**。`[T,T]`。

    ⚠ 与 `time_gamma` 的 `|i−j|/(T−1)` 差一个绝对值。归一化到 `[−1,1]` 与 γ 同一条
    （量纲与 cost∈[0,2] 可比、不随 T 漂移），所以强度参数与 γ 的可直接比。
    """

    if frames < 1:
        raise ValueError("frames must be positive")
    index = torch.arange(frames, device=device, dtype=dtype) / max(frames - 1, 1)
    return index.unsqueeze(1) - index.unsqueeze(0)


def drift_band_variance_gradient(plan: torch.Tensor) -> torch.Tensor:
    r"""`∂W/∂P[a,b] = 2·(m_a − m̄)·d[a,b]`。`[N,T,T]` → `[N,T,T]`。

    `m̄` 的那一项自己消掉了（`Σ_a (m_a − m̄) = 0`），所以形式很干净。
    与 autograd 逐位吻合（`5.6e−17`），且满足二次齐次的 Euler 恒等式
    `Σ P·∇W = 2W`（`5.6e−17`）——后者与 λ 的 `Σ P·∇V = 2V` 同形。

    ⚠ **它是有符号的**（实测范围 `[−0.548, +2.184]`），与 γ/λ/池化那三个非负的
    惩罚不同：某一帧漂移小于平均时，把它往"更偏"的方向推反而更便宜。因此
    `plan_cost` 可以低于纯余弦代价（μ=3 时实测最低 −1.41）。这不影响 Sinkhorn
    的数值稳定（`log_kernel = −cost/ε` 只是变大，本机 μ 到 30 仍有限），但会让
    "惩罚只会抬高代价"这个直觉失效 ⇒ **`value_cost` 纪律更不能破**。
    """

    if plan.ndim != 3:
        raise ValueError(f"plan must be [N,T,T], got {tuple(plan.shape)}")
    if plan.shape[1] != plan.shape[2]:
        raise ValueError("drift band variance gradient needs a square plan")
    frames = plan.shape[1]
    d = normalized_offsets(frames, device=plan.device, dtype=plan.dtype)
    per_frame = (plan * d).sum(dim=2) * frames
    centered = per_frame - per_frame.mean(dim=1, keepdim=True)
    return 2.0 * centered.unsqueeze(2) * d
