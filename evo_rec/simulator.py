"""用户行为模拟器。

一次 rollout = 若干用户 × 若干会话，每个会话是"翻屏—曝光—点击—观看—是否继续"的循环。
兴趣在观看后按强化学习式更新，因此会自发出现"信息茧房"效应：
越是被单一主题投喂，兴趣熵越低，长期满意度越差。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .config import SimConfig
from .policies import PolicyBase
from .world import World


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class RolloutStats:
    impressions: int = 0
    clicks: int = 0
    completions: int = 0
    likes: int = 0
    slates: int = 0
    sessions: int = 0
    watch_time: float = 0.0
    wr_sum: float = 0.0
    div_sum: float = 0.0
    nov_sum: float = 0.0
    exposure: np.ndarray = None            # (V,) 每个视频的曝光次数
    creator_exposure: np.ndarray = None    # (C,) 每个创作者的曝光次数
    steps_per_session: List[int] = field(default_factory=list)
    user_ids: np.ndarray = None
    entropy_final: np.ndarray = None
    entropy_curve: List[float] = field(default_factory=list)


class Simulator:
    def __init__(self, world: World, cfg: SimConfig):
        self.world = world
        self.cfg = cfg

    # ------------------------------------------------------------------
    def rollout(
        self,
        policy: PolicyBase,
        users: np.ndarray,
        sessions: Optional[int] = None,
        eval_seed: int = 0,
        record_curve: bool = True,
    ) -> RolloutStats:
        cfg, w = self.cfg, self.world
        users = np.asarray(users, dtype=np.int64)
        sessions = cfg.sessions if sessions is None else int(sessions)

        w.reset_users(users)
        policy.attach(cfg)
        policy.reset(users)

        rng = np.random.default_rng(eval_seed)
        stats = RolloutStats(
            exposure=np.zeros(w.n_videos, dtype=np.int64),
            creator_exposure=np.zeros(w.n_creators, dtype=np.int64),
            user_ids=users,
        )

        for _ in range(sessions):
            for u in users:
                self._session(policy, int(u), rng, stats)
            if record_curve:
                stats.entropy_curve.append(float(w.interest_entropy(users).mean()))

        ent = w.interest_entropy(users)
        stats.entropy_final = ent
        return stats

    # ------------------------------------------------------------------
    def _session(self, policy: PolicyBase, u: int, rng: np.random.Generator, stats: RolloutStats) -> None:
        cfg, w = self.cfg, self.world
        topic_count = np.zeros(w.n_topics)
        watched_counts = np.zeros(w.n_topics)
        served = np.zeros(w.n_videos, dtype=bool)
        steps = 0

        for _ in range(cfg.max_steps):
            items = np.asarray(policy.select(u, cfg.slate_size, rng, served), dtype=np.int64)
            if items.size == 0:
                break
            steps += 1
            stats.slates += 1
            served[items] = True

            k = items.size
            tt = w.topic[items]
            pos = 1.0 / (1.0 + cfg.position_decay * np.arange(k))
            fatigue = np.exp(-topic_count[tt] / cfg.fatigue_tau)
            rel = w.true_relevance(u, items)
            # 好奇心：用户对"最近没看过的主题"有额外新鲜感
            rel = rel + cfg.novelty_bonus * w.curiosity[u] * w.topic_freshness(u, items)

            p_click = _sigmoid(cfg.ctr_slope * (rel - cfg.ctr_center)) * pos * fatigue
            clicked = rng.random(k) < p_click

            wr_click = cfg.watch_base + cfg.watch_gain * _sigmoid(cfg.watch_slope * (rel - 0.30))
            wr_click = np.clip(wr_click + rng.normal(0.0, cfg.watch_noise, k), 0.02, 1.0)
            wr_glance = rng.uniform(0.0, 0.10, k)
            wr = np.where(clicked, wr_click, wr_glance)

            # ---- 统计
            stats.impressions += k
            stats.clicks += int(clicked.sum())
            stats.watch_time += float((wr * w.duration[items]).sum())
            stats.wr_sum += float(wr.sum())
            completed = clicked & (wr > 0.75)
            stats.completions += int(completed.sum())
            p_like = _sigmoid(cfg.like_gain * (rel - cfg.like_threshold)) * cfg.like_prob
            stats.likes += int((completed & (rng.random(k) < p_like)).sum())
            stats.exposure[items] += 1
            np.add.at(stats.creator_exposure, w.creator[items], 1)
            policy.on_impression(items)

            # ---- 列表多样性与新颖度（须在模型更新前计算）
            p_topic = np.bincount(tt, minlength=w.n_topics)[: w.n_topics] / k
            if k > 1:
                stats.div_sum += (1.0 - float((p_topic ** 2).sum())) / (1.0 - 1.0 / k)
            stats.nov_sum += policy.novelty(u, items)

            # ---- 兴趣演化（真实兴趣）
            np.add.at(topic_count, tt, 1)
            np.add.at(watched_counts, tt, wr)
            for idx in np.flatnonzero(wr > cfg.model_min_watch):
                item = int(items[idx])
                t = int(tt[idx])
                ratio = float(wr[idx])
                lr = cfg.interest_lr * ratio * (1.0 - cfg.cocoon_damping * w.cocoon[u])
                interest = w.interest[u]
                interest *= 1.0 - lr
                interest[t] += lr
                interest /= interest.sum()
                _ = item

            # ---- 在线模型更新
            policy.observe(u, items, wr, clicked)

            # ---- 是否继续下滑
            sat = float(wr.mean())
            p_cont = cfg.continue_base + cfg.continue_gain * (sat - 0.25)
            p_cont = min(cfg.continue_max, max(cfg.continue_min, p_cont))
            if rng.random() > p_cont:
                break

        stats.sessions += 1
        stats.steps_per_session.append(steps)
        # 跨会话记忆：新会话开始时保留衰减后的"最近看过"
        w.recent_topic[u] *= cfg.recent_decay
        w.recent_topic[u] += watched_counts


def run_policy(
    world: World,
    cfg: SimConfig,
    policy: PolicyBase,
    users: np.ndarray,
    sessions: Optional[int] = None,
    eval_seed: int = 0,
    record_curve: bool = True,
) -> RolloutStats:
    """便捷函数：一次完整评估。"""
    return Simulator(world, cfg).rollout(policy, users, sessions, eval_seed, record_curve)
