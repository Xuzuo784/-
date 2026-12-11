"""评估指标。

把模拟器产出的原始计数换算成论文里常用的几类指标：
  - 短期参与：CTR、人均观看时长、完播率、点赞率
  - 列表质量：主题多样性、新颖度、库存覆盖率
  - 生态健康：创作者曝光基尼系数
  - 长期健康：用户兴趣熵保留率（越低越"信息茧房"）
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .world import World


def gini(values: np.ndarray) -> float:
    """基尼系数：0 = 完全平均，趋近 1 = 高度集中。"""
    x = np.sort(np.asarray(values, dtype=np.float64))
    if x.size == 0 or x.sum() <= 0:
        return 0.0
    n = x.size
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x)) / (n * x.sum()) - (n + 1.0) / n)


def entropy_ratio(entropy_final: np.ndarray, entropy_init: np.ndarray) -> float:
    """兴趣熵保留率 H_final / H_init（1 = 兴趣结构不变）。"""
    ratio = entropy_final / np.maximum(entropy_init, 1e-9)
    return float(np.clip(ratio, 0.0, 1.0).mean())


def summarize(stats, world: World) -> Dict[str, float]:
    """把 RolloutStats 汇总为指标字典（含归一化的优化目标分量）。"""
    imp = max(stats.impressions, 1)
    clicks = stats.clicks
    slates = max(stats.slates, 1)

    ctr = clicks / imp
    mean_watch_ratio = stats.wr_sum / imp
    watch_per_impression = stats.watch_time / imp
    completion_rate = stats.completions / max(clicks, 1)
    like_rate = stats.likes / max(clicks, 1)
    mean_steps = float(np.mean(stats.steps_per_session)) if stats.steps_per_session else 0.0

    diversity = stats.div_sum / slates
    novelty = stats.nov_sum / slates
    coverage = float((stats.exposure > 0).mean())
    creator_gini = gini(stats.creator_exposure)

    ent_ratio = entropy_ratio(
        stats.entropy_final, world.entropy_init[stats.user_ids]
    )

    # ---- 归一化目标分量（都落在 [0,1]，便于加权与跨实验比较）
    engagement = float(np.clip(
        0.50 * min(1.0, mean_watch_ratio / 0.5)
        + 0.30 * min(1.0, ctr / 0.5)
        + 0.20 * min(1.0, like_rate / 0.20),
        0.0, 1.0,
    ))
    health = float(np.clip(ent_ratio, 0.0, 1.0))
    fairness = float(np.clip(1.0 - creator_gini, 0.0, 1.0))

    return {
        "impressions": float(stats.impressions),
        "slates": float(stats.slates),
        "ctr": ctr,
        "mean_watch_ratio": mean_watch_ratio,
        "watch_per_impression": watch_per_impression,
        "completion_rate": completion_rate,
        "like_rate": like_rate,
        "mean_steps": mean_steps,
        "diversity": diversity,
        "novelty": novelty,
        "coverage": coverage,
        "creator_gini": creator_gini,
        "interest_entropy_ratio": ent_ratio,
        "engagement": engagement,
        "health": health,
        "fairness": fairness,
    }
