"""进化算法。

包含三部分：
1. 通用实数编码 NSGA-II / 遗传算法（SBX 交叉 + 多项式变异 + 非支配排序 + 拥挤度）
2. PolicyProblem：以"推荐策略权重"为基因，用模拟器 rollout 作为适应度评估
3. SlateProblem：以"一条推荐列表"为基因的列表级多目标优化（用于分析权衡前沿）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .config import EAConfig
from .metrics import summarize
from .policies import (
    GENE_NAMES,
    PolicyBase,
    SegmentPolicy,
    WeightedPolicy,
    normalize_weights,
)
from .simulator import Simulator
from .world import World


# --------------------------------------------------------------------------
# 个体与通用算子
# --------------------------------------------------------------------------
@dataclass
class Individual:
    genes: np.ndarray
    objs: Optional[np.ndarray] = None      # 目标值（越小越好）
    rank: int = 0
    crowd: float = 0.0


class Problem:
    """连续基因的最小化问题基类。"""

    n_genes: int = 0
    n_obj: int = 1
    objective_names: Sequence[str] = ("obj",)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return rng.random(self.n_genes)

    def evaluate(self, genes: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    # ---- SBX 交叉
    def crossover(self, p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator,
                  eta: float, prob: float):
        c1, c2 = p1.copy(), p2.copy()
        if rng.random() > prob:
            return c1, c2
        u = rng.random(self.n_genes)
        beta = np.where(u <= 0.5, (2.0 * u) ** (1.0 / (eta + 1.0)),
                        (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0)))
        c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
        c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
        return np.clip(c1, 0.0, 1.0), np.clip(c2, 0.0, 1.0)

    # ---- 多项式变异
    def mutate(self, g: np.ndarray, rng: np.random.Generator, eta: float, prob: float) -> np.ndarray:
        for i in range(self.n_genes):
            if rng.random() >= prob:
                continue
            u = rng.random()
            if u < 0.5:
                delta = (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0
            else:
                delta = 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0))
            g[i] = float(np.clip(g[i] + delta, 0.0, 1.0))
        return g


# --------------------------------------------------------------------------
# NSGA-II 核心：非支配排序 + 拥挤度
# --------------------------------------------------------------------------
def fast_non_dominated_sort(objs: np.ndarray) -> List[List[int]]:
    n = objs.shape[0]
    dominated_by = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=int)
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(p + 1, n):
            pq = np.all(objs[p] <= objs[q]) and np.any(objs[p] < objs[q])
            qp = np.all(objs[q] <= objs[p]) and np.any(objs[q] < objs[p])
            if pq:
                dominated_by[p].append(q)
                dom_count[q] += 1
            elif qp:
                dominated_by[q].append(p)
                dom_count[p] += 1

    for i in range(n):
        if dom_count[i] == 0:
            fronts[0].append(i)

    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return [f for f in fronts if f]


def crowding_distance(objs: np.ndarray, front: List[int]) -> np.ndarray:
    dist = np.zeros(len(front))
    if len(front) <= 2:
        return np.full(len(front), np.inf)
    for m in range(objs.shape[1]):
        order = np.argsort(objs[front, m])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = objs[front, m].max() - objs[front, m].min()
        if span <= 1e-12:
            continue
        for j in range(1, len(front) - 1):
            dist[order[j]] += (objs[front[order[j + 1]], m] - objs[front[order[j - 1]], m]) / span
    return dist


def assign_rank_crowd(pop: List[Individual]) -> None:
    objs = np.array([ind.objs for ind in pop])
    fronts = fast_non_dominated_sort(objs)
    for r, front in enumerate(fronts):
        dist = crowding_distance(objs, front)
        for j, idx in enumerate(front):
            pop[idx].rank = r
            pop[idx].crowd = float(dist[j])


def tournament(pop: List[Individual], k: int, rng: np.random.Generator) -> int:
    idx = rng.integers(0, len(pop), size=k)
    best = int(idx[0])
    for i in idx[1:]:
        if (pop[i].rank, -pop[i].crowd) < (pop[best].rank, -pop[best].crowd):
            best = int(i)
    return best


# --------------------------------------------------------------------------
# 主循环
# --------------------------------------------------------------------------
@dataclass
class EvolutionResult:
    population: List[Individual]
    history: List[Dict[str, float]]
    best: Individual
    best_metrics: Dict[str, float] = field(default_factory=dict)


def run_evolution(
    problem: Problem,
    cfg: EAConfig,
    init_genes: Optional[List[np.ndarray]] = None,
    logger: Optional[Callable[[str], None]] = None,
) -> EvolutionResult:
    rng = np.random.default_rng(cfg.seed)
    mode = cfg.mode

    pop: List[Individual] = [Individual(problem.sample(rng)) for _ in range(cfg.pop_size)]
    if init_genes:
        for i, g in enumerate(init_genes[: cfg.pop_size]):
            pop[i] = Individual(np.clip(np.asarray(g, dtype=float), 0.0, 1.0))

    for ind in pop:
        ind.objs = problem.evaluate(ind.genes)

    history: List[Dict[str, float]] = []

    def record(gen: int) -> None:
        objs = np.array([ind.objs for ind in pop])
        if mode == "nsga2":
            assign_rank_crowd(pop)
            front = [ind for ind in pop if ind.rank == 0]
            best_scalar = max(problem.scalar_of(ind.objs) for ind in front) if front else np.nan
            row = {
                "generation": gen,
                "best_fitness": float(best_scalar),
                "mean_fitness": float(np.mean([problem.scalar_of(i.objs) for i in pop])),
                "front_size": len(front),
                "spread": float(np.mean([i.crowd for i in front])) if front else 0.0,
            }
        else:
            fits = -objs[:, 0]
            for ind, f in zip(pop, fits):
                ind.rank = 0
                ind.crowd = float(f)
            row = {
                "generation": gen,
                "best_fitness": float(fits.max()),
                "mean_fitness": float(fits.mean()),
                "front_size": 1,
                "spread": float(fits.std()),
            }
        history.append(row)
        if logger and (gen == 0 or gen % 5 == 0 or gen == cfg.n_gen):
            logger(
                f"  gen {gen:3d} | best={row['best_fitness']:.4f} "
                f"mean={row['mean_fitness']:.4f} front={row['front_size']}"
            )

    record(0)

    for gen in range(1, cfg.n_gen + 1):
        offspring: List[Individual] = []
        while len(offspring) < cfg.pop_size:
            p1 = tournament(pop, cfg.tournament_size, rng)
            p2 = tournament(pop, cfg.tournament_size, rng)
            c1, c2 = problem.crossover(pop[p1].genes, pop[p2].genes, rng,
                                       cfg.eta_c, cfg.crossover_rate)
            problem.mutate(c1, rng, cfg.eta_m, cfg.mutation_rate)
            problem.mutate(c2, rng, cfg.eta_m, cfg.mutation_rate)
            for c in (c1, c2):
                if len(offspring) < cfg.pop_size:
                    ind = Individual(c)
                    ind.objs = problem.evaluate(c)
                    offspring.append(ind)

        # (μ + λ) 精英保留：父代与子代合并后截断
        combined = pop + offspring
        if mode == "nsga2":
            assign_rank_crowd(combined)
            combined.sort(key=lambda d: (d.rank, -d.crowd))
        else:
            combined.sort(key=lambda d: d.objs[0])
        pop = combined[: cfg.pop_size]

        if mode == "nsga2":
            assign_rank_crowd(pop)
        record(gen)

    best = select_best(pop, cfg)
    return EvolutionResult(population=pop, history=history, best=best,
                           best_metrics=dict(getattr(problem, "last_metrics", {}) or {}))


def select_best(pop: List[Individual], cfg: EAConfig) -> Individual:
    """GA 直接取最优；NSGA-II 在 Pareto 前沿上按配置权重取最优点。"""
    if cfg.mode != "nsga2":
        return min(pop, key=lambda d: d.objs[0])
    front = [ind for ind in pop if ind.rank == 0]
    if not front:
        return min(pop, key=lambda d: d.objs[0])
    w = cfg.weights
    names = tuple(cfg.objectives)
    # objs 是负的指标值
    score = [sum(w.get(n, 0.0) * (-ind.objs[i]) for i, n in enumerate(names)) for ind in front]
    return front[int(np.argmax(score))]


def pareto_table(pop: List[Individual], names: Sequence[str]) -> List[Dict[str, float]]:
    rows = []
    front = [ind for ind in pop if ind.rank == 0]
    for ind in sorted(front, key=lambda d: d.objs[0]):
        row: Dict[str, float] = {}
        if len(ind.genes) == len(GENE_NAMES):
            row.update({f"w_{n}": float(v) for n, v in zip(GENE_NAMES, ind.genes)})
        for i, n in enumerate(names):
            row[n] = float(-ind.objs[i])
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# 问题 1：推荐策略权重搜索
# --------------------------------------------------------------------------
class PolicyProblem(Problem):
    def __init__(self, world: World, sim: Simulator, users: np.ndarray, cfg: EAConfig,
                 seg_ids: Optional[np.ndarray] = None):
        self.world = world
        self.sim = sim
        self.users = np.asarray(users)
        self.cfg = cfg
        self.seg_ids = seg_ids
        self.n_seg = max(1, int(getattr(cfg, "segments", 1)))
        self.n_genes = len(GENE_NAMES) * (self.n_seg if seg_ids is not None else 1)
        self.objective_names = tuple(cfg.objectives) if cfg.mode == "nsga2" else ("fitness",)
        self.n_obj = len(self.objective_names)
        self.last_metrics: Dict[str, float] = {}

    # ---- 解码
    def decode(self, genes: np.ndarray) -> List[Dict[str, float]]:
        g = np.clip(np.asarray(genes, dtype=float), 0.0, 1.0)
        if self.seg_ids is None:
            return [normalize_weights(dict(zip(GENE_NAMES, g)))]
        blocks = g.reshape(self.n_seg, len(GENE_NAMES))
        return [normalize_weights(dict(zip(GENE_NAMES, b))) for b in blocks]

    def make_policy(self, genes: np.ndarray, name: str = "进化策略") -> PolicyBase:
        wlist = self.decode(genes)
        if self.seg_ids is None:
            return WeightedPolicy(self.world, wlist[0], name=name)
        return SegmentPolicy(self.world, wlist, self.seg_ids, name=name)

    # ---- 适应度
    def scalar_of(self, objs: np.ndarray) -> float:
        if self.cfg.mode != "ga":
            return float(np.dot([self.cfg.weights.get(n, 0.0) for n in self.objective_names], -objs))
        return float(-objs[0])

    def metrics_of(self, genes: np.ndarray) -> Dict[str, float]:
        policy = self.make_policy(genes)
        stats = self.sim.rollout(
            policy, self.users, sessions=self.cfg.eval_sessions,
            eval_seed=self.cfg.eval_seed, record_curve=False,
        )
        return summarize(stats, self.world)

    def evaluate(self, genes: np.ndarray) -> np.ndarray:
        m = self.metrics_of(genes)
        self.last_metrics = m
        if self.cfg.mode == "ga":
            scalar = sum(self.cfg.weights.get(k, 0.0) * m[k] for k in self.cfg.weights)
            return np.array([-scalar])
        return -np.array([m[k] for k in self.objective_names], dtype=float)


# --------------------------------------------------------------------------
# 问题 2：单条推荐列表的多目标优化（列表级 NSGA-II）
# --------------------------------------------------------------------------
class SlateProblem(Problem):
    """基因 = 列表中的 k 个视频 id；目标为相关性 / 主题多样性 / 长尾度。"""

    def __init__(self, world: World, user: int, pool: np.ndarray, k: int):
        self.world = world
        self.user = user
        self.pool = np.asarray(pool, dtype=np.int64)
        self.k = int(k)
        self.n_genes = self.k
        self.objective_names = ("relevance", "diversity", "long_tail")
        self.n_obj = 3
        # 平台侧对相关性的估计（与推荐策略看到的先验一致）
        p = world.interest_prior[user]
        self._rel = (
            0.55 * p[world.topic]
            + 0.16 * world.quality
            + 0.12 * world.style_match[user]
            + 0.10 * world.freshness
        )
        self._long_tail = 1.0 - world.popularity

    # ---- 编码算子
    def sample(self, rng):
        return rng.choice(self.pool, size=self.k, replace=False).astype(np.int64)

    def repair(self, genes, rng):
        out: List[int] = []
        for g in genes:
            g = int(g)
            if g not in out:
                out.append(g)
        while len(out) < self.k:
            c = int(self.pool[rng.integers(0, len(self.pool))])
            if c not in out:
                out.append(c)
        return np.array(out[: self.k], dtype=np.int64)

    def crossover(self, p1, p2, rng, eta, prob):
        if rng.random() > prob:
            return p1.copy(), p2.copy()
        child = list(p1) + list(p2)
        rng.shuffle(child)
        return self.repair(child, rng), self.repair(child[::-1], rng)

    def mutate(self, g, rng, eta, prob):
        for i in range(len(g)):
            if rng.random() < prob:
                g[i] = self.pool[rng.integers(0, len(self.pool))]
        return self.repair(g, rng)

    # ---- 目标
    def evaluate(self, genes):
        items = np.asarray(genes, dtype=np.int64)
        rel = float(self._rel[items].mean())
        topics = self.world.topic[items]
        p = np.bincount(topics, minlength=self.world.n_topics) / self.k
        div = 1.0 - float((p ** 2).sum())
        if self.k > 1:
            div /= 1.0 - 1.0 / self.k
        lt = float(self._long_tail[items].mean())
        return -np.array([rel, div, lt])

    def scalar_of(self, objs):
        return float(-objs.sum())
