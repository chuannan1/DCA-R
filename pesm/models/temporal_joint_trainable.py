"""W＋帧差＋TIRM 的可导读出。

联合分数对两次编码及最终 W 计划回传梯度；配置中的固定系数、尺度和
能量正则作为 buffer 随权重保存，在训练、验证和测试中使用相同取值。
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn
import torch.nn.functional as F

from pesm.models.cross_view_match import TransportConfig, frame_cost
from pesm.models.drift_cost import drift_band_variance_gradient
from pesm.models.uot import batched_sinkhorn_plan


def differentiable_w_plan(cost: torch.Tensor, config: TransportConfig) -> torch.Tensor:
    """[pair,support_frame,query_frame] -> 同形状单位总量 W 计划。

    T 从 cost 动态读取；正式协议 T=8。和原 frame_uot_similarity 一样，
    中间 W 几何快照停止梯度，最后一次 Sinkhorn 的 cost→plan 路径保留梯度。
    """
    if cost.ndim != 3 or min(cost.shape) < 1 or cost.shape[1] != cost.shape[2]:
        raise ValueError("W cost must be nonempty [pair,T,T]")
    with torch.autocast(device_type=cost.device.type, enabled=False):
        cost = cost.float()
        mass = torch.full(cost.shape[:2], 1.0 / cost.shape[1], device=cost.device, dtype=cost.dtype)
        kwargs = dict(epsilon=config.epsilon, mass_relaxation=config.mass_relaxation,
                      max_iter=config.max_iter)
        plan_cost, penalty = cost, None
        if config.drift_mu > 0:
            with torch.no_grad():
                for _ in range(config.order_iters - 1):
                    previous = batched_sinkhorn_plan(plan_cost, mass, mass, **kwargs)
                    penalty = drift_band_variance_gradient(previous)
                    plan_cost = cost + config.drift_mu * penalty
            if penalty is not None:
                # 必须在 no_grad 外重组：[pair,T,T]；否则最终 plan 到编码器的梯度被截断。
                plan_cost = cost + config.drift_mu * penalty
        return batched_sinkhorn_plan(plan_cost, mass, mass, **kwargs)


def _check_features(*features: torch.Tensor) -> None:
    reference = features[0]
    for value in features:
        if (value.ndim != 3 or min(value.shape) < 1 or not value.is_floating_point()
                or value.device != reference.device or value.dtype != reference.dtype
                or value.shape[1:] != reference.shape[1:]):
            raise ValueError("features must share device/dtype/[frame,feature_dim]")
        if not torch.isfinite(value).all():
            raise FloatingPointError("non-finite joint features")


def differentiable_response_similarity(
    support: torch.Tensor, query: torch.Tensor, plan: torch.Tensor, ridge: torch.Tensor | float,
) -> torch.Tensor:
    """[C,T,D]、[Q,T,D]、[Q,C,T,T] -> [Q,C]，保留三个输入的梯度。

    C 为 1-shot 候选类，Q 为 query 数；维度均从运行时输入获得。分母沿用
    原 W 两个边际加固定 train ridge；没有 query 标签，也没有逐 episode 拟合。
    """
    # [C,T,D] × [Q,T,D] -> [Q,C,T_s,T_q]。
    inner = torch.einsum("cid,qjd->qcij", support, query)
    numerator = (plan * inner).sum((-1, -2))
    # 两个边际 [Q,C,T_s] / [Q,C,T_q]，加权能量各归约为 [Q,C]。
    support_energy = (plan.sum(-1) * support.square().sum(-1).unsqueeze(0)).sum(-1)
    query_energy = (plan.sum(-2) * query.square().sum(-1).unsqueeze(1)).sum(-1)
    return numerator / ((support_energy + ridge) * (query_energy + ridge)).sqrt()


def _delta(normalized: torch.Tensor) -> torch.Tensor:
    # [video,frame,feature_dim] -> 同形状；首帧差固定为0，差分挂在到达帧上。
    return torch.cat((torch.zeros_like(normalized[:, :1]), normalized[:, 1:] - normalized[:, :-1]), dim=1)


class TemporalJointReadout(nn.Module):
    """无新增可训练参数的联合头；训练对象是上游共享 TaskAdapter。"""

    def __init__(self, readout: Mapping, transport: Mapping):
        super().__init__()
        self.transport = TransportConfig(**dict(transport))
        if self.transport.shot_aggregation != "feature":
            raise ValueError("joint v1 is the existing 1-shot feature readout")
        if list(readout["branches"]) != ["FRAME_DELTA", "TIRM"] or readout["logit_scale"] != 64:
            raise ValueError("joint branches/temperature differ from the fixed readout")
        self.logit_scale = float(readout["logit_scale"])
        self._fixed = {}
        for name in ("beta", "scale", "energy_ridge"):
            values = list(readout[name])
            if (len(values) != 2 or any(type(v) not in (float, int) or not math.isfinite(v)
                                      or v < 0 or (name != "beta" and v == 0) for v in values)):
                raise ValueError(f"invalid fixed {name}")
            self.register_buffer(name, torch.tensor(values, dtype=torch.float64))
            self._fixed[name] = values

    def assert_fixed_readout(self) -> None:
        for name, values in self._fixed.items():
            got = getattr(self, name)
            if not torch.equal(got, got.new_tensor(values)):
                raise ValueError(f"checkpoint changed fixed joint {name}")

    def forward(self, support, query, temporal_support, temporal_query, text) -> dict[str, torch.Tensor]:
        """四路 [video,T,D] 和 [class,D] 文本 -> scores/logits [query,class]。

        输入为一个 episode，不合并 support/query 或两个干预视图。正式维度
        分别为 [5,8,512] 和 [5,512]；只允许当前已验证的 1-shot 定义。
        """
        _check_features(support, query, temporal_support, temporal_query)
        if support.shape != temporal_support.shape or query.shape != temporal_query.shape:
            raise ValueError("factual/intervened features do not match")
        if (text.ndim != 2 or text.shape != (support.shape[0], support.shape[-1])
                or text.device != support.device or not torch.isfinite(text).all()):
            raise ValueError("text must be finite [class,feature_dim] on the feature device")
        with torch.autocast(device_type=support.device.type, enabled=False):
            support, query = support.float(), query.float()
            temporal_support, temporal_query = temporal_support.float(), temporal_query.float()
            n_way = support.shape[0]
            # [Q,C,T_s,T_q] -> [Q*C,T_s,T_q]；和原 W 相同的连续 pair 布局。
            cost = frame_cost(support, query, n_way=n_way, n_shot=1, shot_aggregation="feature")
            flat = cost.contiguous().reshape(-1, *cost.shape[-2:])
            flat_plan = differentiable_w_plan(flat, self.transport)
            plan = flat_plan.reshape_as(cost)
            visual = 1 - (flat_plan * flat).sum((1, 2)).reshape(cost.shape[:2])
            semantic = F.normalize(query.mean(1), dim=-1) @ F.normalize(text.float(), dim=-1).T
            baseline = visual * semantic

            ns, nq = F.normalize(support, dim=-1), F.normalize(query, dim=-1)
            response_s = ns - F.normalize(temporal_support, dim=-1)
            response_q = nq - F.normalize(temporal_query, dim=-1)
            ridge = self.energy_ridge.to(dtype=support.dtype)
            frame_evidence = differentiable_response_similarity(_delta(ns), _delta(nq), plan, ridge[0])
            temporal_evidence = differentiable_response_similarity(response_s, response_q, plan, ridge[1])
            # [Q,C] 两路 -> [Q,C,branch=2]；仅沿候选类 C 中心化，不混合 query。
            evidence = torch.stack((frame_evidence, temporal_evidence), dim=-1)
            contrast = evidence.double() - evidence.double().mean(-2, keepdim=True)
            weight = self.beta / (self.logit_scale * self.scale)  # 固定 [branch=2]。
            scores = (baseline.double() + (contrast * weight).sum(-1)).to(baseline.dtype)
            logits = scores * self.logit_scale
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite joint logits")
            return {"scores": scores, "logits": logits, "baseline": baseline,
                    "frame_evidence": frame_evidence, "temporal_evidence": temporal_evidence,
                    "plan": plan}
