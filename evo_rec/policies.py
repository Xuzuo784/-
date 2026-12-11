"""推荐策略。

所有策略共享同一个"平台侧在线兴趣模型"（OnlineUserModel）：
它只能看到带盲区的先验 + 用户真实观看反馈，因此策略之间的差异
只来自"如何打分与如何选列表"，比较是公平的。

进化算法搜索的对象是 WeightedPolicy 的 7 维权重向量。
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np

from .world import W_FRESH, W_INTEREST, W_QUALITY, W_STYLE, World

GENE_NAMES = ("rel", "pop", "fresh", "nov", "fair", "rand", "div")
EXPLORE_GAIN = 0.5          # 主题级探索加成的最大强度


# --------------------------------------------------------------------------
# 平台侧在线兴趣估计
# --------------------------------------------------------------------------
class OnlineUserModel:
    """用曝光反馈在线修正对用户兴趣的估计（上下文 bandit 的简化版）。"""

    def __init__(self, world: World, min_watch: float = 0.2):
        self.world = world
        self.min_watch = min_watch
        self.est = world.interest_prior.copy()               # (U,T)
        self.recent = np.zeros((world.n_users, world.n_topics), dtype=np.float64)

    def relevance(self, u: int) -> np.ndarray:
        w = self.world
        return (
            W_INTEREST * self.est[u][w.topic]
            + W_QUALITY * w.quality
            + W_STYLE * w.style_match[u]
            + W_FRESH * w.freshness
        )

    def novelty_scores(self, u: int) -> np.ndarray:
        """主题在最近窗口内出现越多，新颖度越低。"""
        w = self.world
        return 1.0 - np.minimum(1.0, self.recent[u][w.topic] / 3.0)

    def observe(self, u: int, items: np.ndarray, wr: np.ndarray, clicked: np.ndarray) -> None:
        w = self.world
        tt = w.topic[items]
        # 历史窗口缓慢衰减
        self.recent[u] *= 0.88
        np.add.at(self.recent[u], tt, 1.0)

        est = self.est[u]
        for idx in range(len(items)):
            t = int(tt[idx])
            ratio = float(wr[idx])
            if ratio >= self.min_watch:
                lr = 0.25 * ratio
                est *= 1.0 - lr
                est[t] += lr
            elif clicked[idx]:
                # 点了但秒滑：轻微负反馈
                est[t] *= 0.97
            else:
                continue
            est /= est.sum()
            self.est[u] = est


# --------------------------------------------------------------------------
# 策略基类
# --------------------------------------------------------------------------
class PolicyBase:
    name = "Base"

    def __init__(self, world: World):
        self.world = world
        self.sim = world.item_sim
        self.model: Optional[OnlineUserModel] = None
        self.exposure: np.ndarray = np.zeros(world.n_creators)
        self.min_watch: float = 0.2

    # --- 生命周期
    def attach(self, sim_cfg) -> None:
        """由 Simulator 注入模拟器配置（只读取在线模型相关参数）。"""
        self.min_watch = float(getattr(sim_cfg, "model_min_watch", 0.2))

    def reset(self, users: np.ndarray) -> None:
        self.model = OnlineUserModel(self.world, self.min_watch)
        self.exposure = np.zeros(self.world.n_creators)

    def observe(self, u: int, items: np.ndarray, wr: np.ndarray, clicked: np.ndarray) -> None:
        assert self.model is not None
        self.model.observe(u, items, wr, clicked)

    def on_impression(self, items: np.ndarray) -> None:
        np.add.at(self.exposure, self.world.creator[items], 1.0)

    def novelty(self, u: int, items: np.ndarray) -> float:
        assert self.model is not None
        return float(self.model.novelty_scores(u)[items].mean())

    # --- 核心接口
    def select(self, u: int, k: int, rng: np.random.Generator, served: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # --- 工具：MMR 贪心重排
    def _mmr(self, score: np.ndarray, k: int, lam: float, served: np.ndarray) -> np.ndarray:
        V = score.shape[0]
        picks = np.empty(k, dtype=np.int64)
        n = 0
        penalty = np.zeros(V)
        blocked = served.copy()
        for _ in range(k):
            obj = score - lam * penalty
            obj[blocked] = -np.inf
            i = int(np.argmax(obj))
            if not np.isfinite(obj[i]):
                break
            picks[n] = i
            n += 1
            blocked[i] = True
            np.maximum(penalty, self.sim[i], out=penalty)
        return picks[:n]


class RandomPolicy(PolicyBase):
    name = "随机"

    def select(self, u, k, rng, served):
        pool = np.flatnonzero(~served)
        if pool.size == 0:
            return np.empty(0, dtype=np.int64)
        k = min(k, pool.size)
        return rng.choice(pool, size=k, replace=False)


class PopularityPolicy(PolicyBase):
    name = "热门"

    def select(self, u, k, rng, served):
        return self._mmr(self.world.popularity.copy(), k, 0.0, served)


class ContentPolicy(PolicyBase):
    """纯内容匹配（只看向相关性，贪心 Top-K）。"""

    name = "内容匹配"

    def select(self, u, k, rng, served):
        assert self.model is not None
        return self._mmr(self.model.relevance(u), k, 0.0, served)


class MMRPolicy(PolicyBase):
    """相关性 + 固定强度的多样性重排（经典启发式基线）。"""

    name = "MMR多样性"

    def __init__(self, world: World, lam: float = 0.55):
        super().__init__(world)
        self.lam = lam

    def select(self, u, k, rng, served):
        assert self.model is not None
        return self._mmr(self.model.relevance(u), k, self.lam, served)


class WeightedPolicy(PolicyBase):
    """进化算法优化的加权打分策略（本项目的核心个体）。

    基因 = [6 个全局打分权重, MMR 强度, T 个主题级探索强度]
    主题级探索项会随"该主题已被看过"而自动衰减，形成退火式探索。
    """

    name = "进化策略"

    def __init__(
        self,
        world: World,
        weights: Dict[str, float],
        boost: Optional[np.ndarray] = None,
        name: str = "进化策略",
    ):
        super().__init__(world)
        self.name = name
        self.weights = normalize_weights(weights)
        T = world.n_topics
        self.boost = np.zeros(T) if boost is None else np.clip(np.asarray(boost, float), 0, 1)

    def scores(self, u: int, rng: np.random.Generator) -> np.ndarray:
        return self._scores_with(self.weights, u, rng)

    def _scores_with(self, w: Dict[str, float], u: int, rng: np.random.Generator) -> np.ndarray:
        assert self.model is not None
        rel = self.model.relevance(u)
        nov = self.model.novelty_scores(u)
        ref = max(float(self.exposure.max()), 1.0)
        fair = 1.0 - self.exposure[self.world.creator] / ref
        s = (
            w["rel"] * rel
            + w["pop"] * self.world.popularity
            + w["fresh"] * self.world.freshness
            + w["nov"] * nov
            + w["fair"] * fair
        )
        if w["rand"] > 0:
            s = s + w["rand"] * rng.random(self.world.n_videos)
        if self.boost.any():
            # 主题级探索：越少被看到的主题获得越强的加成，且随曝光自动退火
            s = s + EXPLORE_GAIN * self.boost[self.world.topic] * nov
        return s

    def select(self, u, k, rng, served):
        return self._mmr(self.scores(u, rng), k, self.weights["div"], served)


class SegmentPolicy(WeightedPolicy):
    """分群策略：每个用户群使用一组独立的进化权重。"""

    name = "进化分群策略"

    def __init__(self, world: World, weights_list, seg_ids: np.ndarray,
                 boost: Optional[np.ndarray] = None, name: str = "进化分群策略"):
        super().__init__(world, weights_list[0], boost=boost, name=name)
        self.weights_list = [normalize_weights(w) for w in weights_list]
        self.seg_ids = np.asarray(seg_ids, dtype=np.int64)

    def select(self, u, k, rng, served):
        w = self.weights_list[self.seg_ids[u]]
        return self._mmr(self._scores_with(w, u, rng), k, w["div"], served)


# --------------------------------------------------------------------------
# 工具函数
# --------------------------------------------------------------------------
def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """前 6 个打分权重归一化到和为 1；div 是 MMR 强度，单独保留在 [0,1]。"""
    out = {k: float(max(0.0, weights.get(k, 0.0))) for k in GENE_NAMES}
    s = sum(out[k] for k in GENE_NAMES[:6])
    if s <= 1e-9:
        out["rel"] = 1.0
        s = 1.0
    for k in GENE_NAMES[:6]:
        out[k] /= s
    out["div"] = float(np.clip(out["div"], 0.0, 1.0))
    return out


def genome_to_weights(genes: Iterable[float]) -> Dict[str, float]:
    g = np.asarray(list(genes), dtype=np.float64)
    return normalize_weights(dict(zip(GENE_NAMES, g[: len(GENE_NAMES)])))


def weights_to_genome(weights: Dict[str, float]) -> np.ndarray:
    w = normalize_weights(weights)
    return np.array([w[k] for k in GENE_NAMES], dtype=np.float64)


def genome_to_params(genes: Iterable[float], n_topics: int):
    """把完整基因串解码为 (权重字典, 主题探索向量)。"""
    g = np.asarray(list(genes), dtype=np.float64)
    weights = genome_to_weights(g)
    boost = np.clip(g[len(GENE_NAMES): len(GENE_NAMES) + n_topics], 0.0, 1.0)
    if boost.size < n_topics:
        boost = np.pad(boost, (0, n_topics - boost.size))
    return weights, boost


def params_to_genome(weights: Dict[str, float], boost: Optional[np.ndarray] = None) -> np.ndarray:
    w = weights_to_genome(weights)
    if boost is None:
        return w
    return np.concatenate([w, np.clip(np.asarray(boost, dtype=np.float64), 0.0, 1.0)])


def kmeans_segments(features: np.ndarray, k: int, seed: int = 0, iters: int = 30) -> np.ndarray:
    """对用户先验做简单 k-means，得到平台可观测的用户分群。"""
    rng = np.random.default_rng(seed)
    n = features.shape[0]
    k = min(k, n)
    centers = features[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        d = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)
        for j in range(k):
            mask = labels == j
            if mask.any():
                centers[j] = features[mask].mean(axis=0)
    return labels
