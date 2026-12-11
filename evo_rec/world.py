"""虚拟短视频世界。

上帝视角的真实结构在这里定义：
  - 视频：主题、质量、时长、创作者、新鲜度、风格向量
  - 用户：兴趣分布、风格偏好、好奇心、信息茧房易感度
  - 平台先验：带"盲区"的初始兴趣估计（推荐系统看到的只是估计值）

推荐算法只能看到 ``interest_prior`` / ``true_relevance`` 之外的估计信息，
真实兴趣 ``interest`` 只用于模拟器内部计算用户行为，从而避免"作弊"。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .config import WorldConfig

TOPIC_NAMES: List[str] = [
    "搞笑", "美食", "萌宠", "游戏", "美妆", "健身", "科技", "旅行", "音乐", "影视",
    "情感", "汽车", "母婴", "财经",
]

# 真实相关性权重（上帝视角），模拟器与推荐侧的估计形式保持一致
W_INTEREST = 0.55
W_QUALITY = 0.16
W_STYLE = 0.12
W_FRESH = 0.10


def topic_name(i: int) -> str:
    return TOPIC_NAMES[i] if i < len(TOPIC_NAMES) else f"T{i}"


@dataclass
class World:
    cfg: WorldConfig
    n_topics: int
    n_videos: int
    n_users: int
    n_creators: int

    # ---- 静态特征 ----
    topic: np.ndarray          # (V,) int
    quality: np.ndarray        # (V,) [0,1]
    duration: np.ndarray       # (V,) 秒
    creator: np.ndarray        # (V,) int
    freshness: np.ndarray      # (V,) [0,1]
    popularity: np.ndarray     # (V,) [0,1] 平台侧热度先验
    style: np.ndarray          # (V,S) 单位向量
    topic_onehot: np.ndarray   # (V,T) float32
    item_sim: np.ndarray       # (V,V) float32 内容相似度，用于 MMR

    # ---- 用户 ----
    interest0: np.ndarray      # (U,T) 初始真实兴趣
    interest: np.ndarray       # (U,T) 动态真实兴趣
    interest_prior: np.ndarray # (U,T) 平台先验（有盲区）
    style_pref: np.ndarray     # (U,S)
    style_match: np.ndarray    # (U,V) [0,1]
    curiosity: np.ndarray      # (U,)
    cocoon: np.ndarray         # (U,) 信息茧房易感度
    entropy_init: np.ndarray   # (U,) 初始兴趣熵

    users: np.ndarray          # 全部用户 id
    recent_topic: np.ndarray   # (U,T) 跨会话"最近看过"的主题记忆
    blind_topics: np.ndarray   # 平台先验的系统性盲区主题（仅用于分析，算法不可见）

    # ---------------------------------------------------------------- 方法
    def true_relevance(self, u: int, items: np.ndarray) -> np.ndarray:
        """上帝视角的相关性，仅模拟器可用。"""
        t = self.topic[items]
        return (
            W_INTEREST * self.interest[u][t]
            + W_QUALITY * self.quality[items]
            + W_STYLE * self.style_match[u][items]
            + W_FRESH * self.freshness[items]
        )

    def reset_users(self, user_ids: np.ndarray) -> None:
        """把参与本轮模拟的用户恢复到初始状态。"""
        self.interest[user_ids] = self.interest0[user_ids]
        self.recent_topic[user_ids] = 0.0

    def topic_freshness(self, u: int, items: np.ndarray) -> np.ndarray:
        """跨会话的新颖度信号：最近越少看该主题，值越接近 1。"""
        return 1.0 - np.minimum(1.0, self.recent_topic[u][self.topic[items]] / 2.0)

    def interest_entropy(self, user_ids: np.ndarray) -> np.ndarray:
        p = self.interest[user_ids]
        return -(p * np.log(p + 1e-12)).sum(axis=1)

    # ---------------------------------------------------------------- 构建
    @classmethod
    def build(cls, cfg: WorldConfig) -> "World":
        rng = np.random.default_rng(cfg.seed)
        T, V, U, C, S = (
            cfg.n_topics, cfg.n_videos, cfg.n_users, cfg.n_creators, cfg.style_dim
        )

        # --- 主题热度（长尾分布）
        topic_p = 1.0 / np.arange(1, T + 1) ** 0.8
        topic_p = topic_p / topic_p.sum()

        # --- 创作者：每个创作者有自己的主攻赛道和质量水平
        creator_topic = rng.choice(T, size=C, p=topic_p)
        creator_skill = rng.beta(2.5, 2.0, size=C)          # 创作者质量先验

        # --- 视频
        creator = rng.integers(0, C, size=V)
        video_topic = np.where(
            rng.random(V) < 0.75,
            creator_topic[creator],
            rng.choice(T, size=V, p=topic_p),
        ).astype(np.int64)

        quality = np.clip(
            0.55 * creator_skill[creator] + 0.45 * rng.beta(2.5, 2.5, size=V), 0.0, 1.0
        )
        duration = np.clip(rng.lognormal(mean=np.log(22.0), sigma=0.55, size=V), 5.0, 90.0)
        freshness = rng.beta(2.0, 2.0, size=V)

        # 平台热度先验：质量 + 新鲜度 + 噪声（与真实兴趣无关，避免"热度=正确"）
        popularity = 0.45 * quality + 0.25 * freshness + 0.30 * rng.random(V)
        popularity = (popularity - popularity.min()) / (np.ptp(popularity) + 1e-9)

        style = rng.normal(size=(V, S))
        style /= np.linalg.norm(style, axis=1, keepdims=True)

        topic_onehot = np.zeros((V, T), dtype=np.float32)
        topic_onehot[np.arange(V), video_topic] = 1.0

        # 内容相似度 = 0.82 * 同主题 + 0.18 * 风格余弦（归一到 [0,1]）
        cos = (style @ style.T) * 0.5 + 0.5
        same = (video_topic[:, None] == video_topic[None, :]).astype(np.float32)
        item_sim = (0.82 * same + 0.18 * cos).astype(np.float32)

        # --- 用户真实兴趣：稀疏 Dirichlet 后锐化
        interest = rng.dirichlet(np.full(T, 0.4), size=U)
        interest = interest ** 1.4
        interest /= interest.sum(axis=1, keepdims=True)

        style_pref = rng.normal(size=(U, S))
        style_pref /= np.linalg.norm(style_pref, axis=1, keepdims=True)
        style_match = ((style_pref @ style.T) * 0.5 + 0.5).astype(np.float32)

        curiosity = rng.beta(2.0, 2.0, size=U)
        cocoon = rng.beta(2.0, 3.0, size=U)

        # --- 平台先验：真实兴趣 + 噪声；对少数主题存在"系统性盲区"
        prior = 0.82 * interest + 0.18 * rng.dirichlet(np.full(T, 0.6), size=U)
        prior /= prior.sum(axis=1, keepdims=True)
        blind_topics = rng.choice(T, size=min(cfg.blind_spots, T), replace=False)
        prior[:, blind_topics] *= 0.08
        prior += cfg.prior_noise * rng.random((U, T)) * 0.01
        prior /= prior.sum(axis=1, keepdims=True)

        entropy_init = -(interest * np.log(interest + 1e-12)).sum(axis=1)

        return cls(
            cfg=cfg,
            n_topics=T,
            n_videos=V,
            n_users=U,
            n_creators=C,
            topic=video_topic,
            quality=quality.astype(np.float64),
            duration=duration.astype(np.float64),
            creator=creator.astype(np.int64),
            freshness=freshness.astype(np.float64),
            popularity=popularity.astype(np.float64),
            style=style.astype(np.float32),
            topic_onehot=topic_onehot,
            item_sim=item_sim,
            interest0=interest.astype(np.float64),
            interest=interest.copy().astype(np.float64),
            interest_prior=prior.astype(np.float64),
            style_pref=style_pref.astype(np.float32),
            style_match=style_match,
            curiosity=curiosity.astype(np.float64),
            cocoon=cocoon.astype(np.float64),
            entropy_init=entropy_init.astype(np.float64),
            users=np.arange(U),
            recent_topic=np.zeros((U, T), dtype=np.float64),
            blind_topics=np.asarray(blind_topics, dtype=np.int64),
        )

    # ---------------------------------------------------------------- 描述
    def summary(self) -> Dict[str, float]:
        return {
            "n_videos": self.n_videos,
            "n_users": self.n_users,
            "n_creators": self.n_creators,
            "n_topics": self.n_topics,
            "avg_duration": float(self.duration.mean()),
            "topic_entropy": float(
                -(np.bincount(self.topic, minlength=self.n_topics) / self.n_videos
                  * np.log(np.bincount(self.topic, minlength=self.n_topics) / self.n_videos + 1e-12)).sum()
            ),
            "init_interest_entropy": float(self.entropy_init.mean()),
        }
