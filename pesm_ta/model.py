"""TaskAdapter encoder used by the DCA-R temporal models."""
from __future__ import annotations

from pathlib import Path
import sys

import torch

from dcar.upstream import verify_taskadapter


_OFFICIAL_ROOT = Path(__file__).resolve().parents[1] / ".vendor/task_adapter"
_CLASS_CACHE = None


def configure_taskadapter(path: Path) -> None:
    global _OFFICIAL_ROOT
    _OFFICIAL_ROOT = Path(path).resolve()


def ensure_official_importable() -> Path:
    root = verify_taskadapter(_OFFICIAL_ROOT)
    for name in ("models", "module_adapter", "utils"):
        module = sys.modules.get(name)
        if module is not None and Path(getattr(module, "__file__", "")).resolve() != root / f"{name}.py":
            raise RuntimeError(f"module name collision: {name}; run DCA-R in a fresh Python process")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _define_class():
    global _CLASS_CACHE
    if _CLASS_CACHE is not None:
        return _CLASS_CACHE
    ensure_official_importable()
    from models import TaskAdapter

    class TaskAdapterEncoder(TaskAdapter):
        def encode_episode_features(self, x: torch.Tensor, label: torch.Tensor):
            # label: [class, support+query]，全局类别索引保留在 CPU；文本表在模型设备。
            label_idx = list(label[:, 0].numpy())
            sem_feat = self.sem_embedding[label_idx]
            _, channel, height, width = x.shape
            # [video*frame,C,H,W] -> [video,frame=8,C,H,W]。
            # video=way*(shot+query)，由当前 1-shot/5-shot 配置静态确定。
            x = x.reshape(self.n_way * (self.n_query + self.n_support), 8, channel, height, width)
            x = x.permute(0, 2, 1, 3, 4)
            x = x.reshape(self.n_way, self.n_query + self.n_support, channel, 8, height, width)
            # 类内支持/查询切分后分别编码，保持 task attention 的原视频分组。
            support_images = x[:, :self.n_support].reshape(self.n_way * self.n_support, channel, 8, height, width)
            query_images = x[:, self.n_support:].reshape(self.n_way * self.n_query, channel, 8, height, width)
            support = self.feature(support_images).reshape(self.n_way * self.n_support, 8, -1)
            query = self.feature(query_images).reshape(self.n_way * self.n_query, 8, -1)
            # [support_video,frame,feature_dim]、[query_video,frame,feature_dim]、[class,feature_dim]。
            # feature_dim 由骨干动态返回；论文使用 CLIP ViT-B/16，feature_dim=512。
            return support, query, sem_feat

    _CLASS_CACHE = TaskAdapterEncoder
    return _CLASS_CACHE


def build_model(*, n_way, n_shot, n_query, dataset, matcher="frame_uot", pesm_config=None):
    if matcher != "frame_uot":
        raise ValueError("the publication model uses the DCA-R OT readout")
    return _define_class()(n_way, n_shot, n_query, dataset)
