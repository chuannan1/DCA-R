"""Finite-iteration unbalanced Sinkhorn transport used by DCA-R."""
from __future__ import annotations
import math
import torch


def _require_finite(stage: str, *tensors: torch.Tensor) -> None:
    if any(tensor.dtype != torch.float32 for tensor in tensors):
        raise TypeError(f"{stage} tensors must stay fp32")
    if any(not torch.isfinite(tensor).all() for tensor in tensors):
        raise FloatingPointError(f"non-finite value in UOT {stage}")


def _relaxation_taus(
    epsilon: float, mass_relaxation: float, mass_relaxation_query: float | None,
) -> tuple[float, float]:
    """把质量松弛换算成两侧的 Sinkhorn 阻尼系数 `(tau_support, tau_query)`。

    `tau = ρ/(ρ+ε)`：`tau=1` 是硬边际（平衡 OT），`tau<1` 允许该侧丢弃质量。

    ## 为什么要两个（W1 的全部内容）

    既有的不平衡 OT 方案在两侧用**同一个**强度——DeepEMD (CVPR'20) Eq.11-12 的
    权重规则两侧相同，TSAM (arXiv:2408.12475) Eq.6 的两个 KL 项共用一个 τ。
    于是**"放松哪一侧"这个问题在它们的形式里不可问**。

    而本仓测出两侧并不对称：保证 query 每帧被匹配比保证 support 每帧被匹配值
    **+0.96 pp**（rz_v1 §3.2 的两个 Chamfer 半边，t=5.71/7.97，两骨干同向）。
    query 帧是**被分类对象的证据**，漏一帧就丢 1/T 判别信息；support 帧是**模板**，
    没用满只是容量闲置。⇒ 松弛强度必须能分开给。

    `mass_relaxation_query=None` 时两侧同值 ⇒ 与拆分之前**逐位一致**
    （`test_asymmetric_relaxation` 守这条）。
    """

    if epsilon <= 0 or mass_relaxation <= 0:
        raise ValueError("UOT epsilon and mass_relaxation must be positive")
    tau_support = float(mass_relaxation) / (float(mass_relaxation) + float(epsilon))
    if mass_relaxation_query is None:
        return tau_support, tau_support
    if mass_relaxation_query <= 0:
        raise ValueError("UOT mass_relaxation_query must be positive")
    tau_query = float(mass_relaxation_query) / (float(mass_relaxation_query) + float(epsilon))
    return tau_support, tau_query


def batched_sinkhorn_plan(
    cost: torch.Tensor,
    support_mass: torch.Tensor,
    query_mass: torch.Tensor,
    *,
    epsilon: float,
    mass_relaxation: float,
    max_iter: int,
    mass_relaxation_query: float | None = None,
    raw_stats: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """只求**传输计划**（不求距离）。每个 [Ks,Kq] 矩阵总量归一化为 1，
    行/列边际仍是 UOT 软约束；可选 raw_stats 只记录归一化前的对数计划。

    存在的理由：H1 的线性化外循环需要上一轮的计划来算 `∇V`，而
    `batched_sinkhorn_distance` 只返回距离。两者**共用同一段迭代**（下面的
    `_sinkhorn_log_plan`），所以不存在"两条实现漂移"的风险。
    """

    raw_output = {"raw_stats": raw_stats} if raw_stats is not None else {}
    return _sinkhorn_log_plan(
        cost, support_mass, query_mass,
        epsilon=epsilon, mass_relaxation=mass_relaxation, max_iter=max_iter,
        mass_relaxation_query=mass_relaxation_query,
        **raw_output,
    ).exp()


def _sinkhorn_log_plan(
    cost: torch.Tensor,
    support_mass: torch.Tensor,
    query_mass: torch.Tensor,
    *,
    epsilon: float,
    mass_relaxation: float,
    max_iter: int,
    mass_relaxation_query: float | None = None,
    raw_stats: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """批量 Sinkhorn 的对数域计划。`batched_sinkhorn_distance` 与
    `batched_sinkhorn_plan` 都走这里 ⇒ 单一实现，不会漂移。"""

    if epsilon <= 0 or mass_relaxation <= 0:
        raise ValueError("UOT epsilon and mass_relaxation must be positive")
    iterations = min(int(max_iter), 30)
    if iterations < 1:
        raise ValueError("UOT max_iter must be at least one")
    if cost.ndim != 3:
        raise ValueError(f"batched cost must be [N,Ks,Kq], got {tuple(cost.shape)}")
    if support_mass.shape != cost.shape[:2] or query_mass.shape != (cost.shape[0], cost.shape[2]):
        raise ValueError("batched masses must match the cost matrix shape")
    cost_fp32 = cost.float()
    a = _normalize_mass_batched(support_mass)
    b = _normalize_mass_batched(query_mass)
    log_a, log_b = a.log(), b.log()
    log_kernel = -cost_fp32 / float(epsilon)
    # 与单样本版同一条换算，见 `_relaxation_taus`。`log_u`=support 侧、
    # `log_v`=query 侧；`mass_relaxation_query=None` 时两侧同值 ⇒ 逐位一致。
    tau_support, tau_query = _relaxation_taus(
        epsilon, mass_relaxation, mass_relaxation_query,
    )
    log_u = torch.zeros_like(log_a)
    log_v = torch.zeros_like(log_b)
    _require_finite("inputs", cost_fp32, a, b, log_kernel)
    for _ in range(iterations):
        log_u = tau_support * (log_a - torch.logsumexp(log_kernel + log_v.unsqueeze(1), dim=2))
        log_v = tau_query * (log_b - torch.logsumexp(log_kernel + log_u.unsqueeze(2), dim=1))
    log_plan = log_u.unsqueeze(2) + log_kernel + log_v.unsqueeze(1)
    if raw_stats is not None:
        # [pair,support_frame,query_frame]；仅保存快照，不改变历史归一化运算。
        raw_stats["log_plan"] = log_plan.detach()
    log_plan = log_plan - torch.logsumexp(
        log_plan.reshape(log_plan.shape[0], -1), dim=1
    ).view(-1, 1, 1)
    _require_finite("output", log_plan)
    return log_plan


def _normalize_mass_batched(mass: torch.Tensor) -> torch.Tensor:
    """`_normalize_mass` 的逐行版本——两次归一化的顺序必须一致，否则与单样本版差在末位。"""

    normalized = mass.float().clamp_min(1e-12)
    normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    normalized = normalized.clamp_min(1e-12)
    return normalized / normalized.sum(dim=-1, keepdim=True)
