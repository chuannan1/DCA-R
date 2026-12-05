"""Frame transport configuration and pairwise cosine costs."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class TransportConfig:
    epsilon: float = 0.01
    mass_relaxation: float = 1.0
    max_iter: int = 30
    drift_mu: float = 0.3
    order_iters: int = 2
    shot_aggregation: str = "feature"

    def __post_init__(self):
        for name in ("epsilon", "mass_relaxation", "drift_mu"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (
                name != "drift_mu" and value == 0
            ):
                raise ValueError(f"invalid {name}: {value}")
        if type(self.max_iter) is not int or not 1 <= self.max_iter <= 30:
            raise ValueError("max_iter must be an integer in [1,30], the production solver limit")
        if type(self.order_iters) is not int or self.order_iters not in (1, 2):
            raise ValueError("W uses one or two outer iterations; no damping is implemented")
        if self.shot_aggregation not in ("feature", "distance"):
            raise ValueError("shot_aggregation must be feature|distance")

    def baseline_kwargs(self):
        return dict(asdict(self), drift_mode="band")


def frame_cost(
    support: torch.Tensor, query: torch.Tensor, *, n_way: int, n_shot: int,
    shot_aggregation: str,
) -> torch.Tensor:
    """[S,T,D], [Q,T,D] -> [Q,S_eff,T,T]，S_eff=N 或 N*K。"""
    if support.ndim != 3 or query.ndim != 3:
        raise ValueError("features must be [video,frame,feature_dim]")
    if n_way < 1 or n_shot < 1 or min(*support.shape, *query.shape) < 1:
        raise ValueError("way, shot and all feature dimensions must be positive")
    if support.shape[0] != n_way * n_shot or support.shape[1:] != query.shape[1:]:
        raise ValueError("support rows or shared frame/feature dimensions are inconsistent")
    if support.device != query.device or not support.is_floating_point() or not query.is_floating_point():
        raise ValueError("support/query must be floating tensors on the same device")
    if not torch.isfinite(support).all() or not torch.isfinite(query).all():
        raise FloatingPointError("non-finite input features")
    if shot_aggregation not in ("feature", "distance"):
        raise ValueError("shot_aggregation must be feature|distance")
    support = support.float()
    if n_shot > 1 and shot_aggregation == "feature":
        # [S=N*K,T,D] -> [N,K,T,D] -> [N,T,D]；先平均原始特征再归一化，与 B 相同。
        support = support.reshape(n_way, n_shot, *support.shape[1:]).mean(1)
    support = F.normalize(support, dim=-1)
    query = F.normalize(query.float(), dim=-1)
    # s=支持视频，q=query 视频，i/j=两侧帧，d=动态推断的 feature_dim。
    return 1.0 - torch.einsum("sid,qjd->qsij", support, query)
