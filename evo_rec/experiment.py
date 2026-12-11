"""实验主流程：基线 vs 进化算法，训练/测试用户分离，输出指标、图表与摘要。"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Config
from .ea import EvolutionResult, PolicyProblem, SlateProblem, pareto_table, run_evolution
from .metrics import summarize
from .policies import (
    GENE_NAMES,
    ContentPolicy,
    MMRPolicy,
    PolicyBase,
    PopularityPolicy,
    RandomPolicy,
    kmeans_segments,
    params_to_genome,
)
from .plots import (
    plot_convergence,
    plot_entropy,
    plot_lorenz,
    plot_metrics,
    plot_slate_pareto,
    plot_tradeoff,
)
from .simulator import Simulator
from .world import World, topic_name

KEY_METRICS = [
    "ctr", "mean_watch_ratio", "mean_steps", "diversity",
    "coverage", "interest_entropy_ratio", "creator_gini",
    "engagement", "health", "fairness",
]


# --------------------------------------------------------------------------
def evaluate_policy(
    world: World,
    sim: Simulator,
    factory: Callable[[], PolicyBase],
    users: np.ndarray,
    seeds: List[int],
    sessions: Optional[int] = None,
):
    """多随机种子评估，返回 (均值, 标准差, 兴趣熵曲线, 创作者曝光向量)。"""
    rows, curves = [], []
    exposure = np.zeros(world.n_creators)
    for s in seeds:
        stats = sim.rollout(factory(), users, sessions=sessions, eval_seed=int(s))
        rows.append(summarize(stats, world))
        curves.append(stats.entropy_curve)
        exposure = stats.creator_exposure
    keys = list(rows[0].keys())
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    std = {k: float(np.std([r[k] for r in rows])) for k in keys}
    curve = np.mean(np.array(curves, dtype=float), axis=0).tolist()
    return mean, std, curve, exposure


def _seed_genomes(n_seg: int) -> List[np.ndarray]:
    """把几个先验策略作为初始个体（热启动），并扩展为分群基因串。"""
    seeds = [
        dict(rel=1.0, pop=0.0, fresh=0.0, nov=0.0, fair=0.0, rand=0.0, div=0.0),
        dict(rel=1.0, pop=0.0, fresh=0.0, nov=0.0, fair=0.0, rand=0.0, div=0.5),
        dict(rel=0.0, pop=1.0, fresh=0.0, nov=0.0, fair=0.0, rand=0.0, div=0.0),
        dict(rel=0.7, pop=0.15, fresh=0.05, nov=0.4, fair=0.1, rand=0.1, div=0.3),
        dict(rel=0.6, pop=0.1, fresh=0.1, nov=0.2, fair=0.3, rand=0.1, div=0.4),
    ]
    out = []
    for s in seeds:
        block = params_to_genome(s)
        out.append(np.tile(block, n_seg))
    return out


# --------------------------------------------------------------------------
def run_experiment(cfg: Config, verbose: bool = True) -> Dict[str, object]:
    t0 = time.time()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    # ---------------- 世界与数据划分 ----------------
    world = World.build(cfg.world)
    sim = Simulator(world, cfg.sim)
    log(f"[世界] 视频 {world.n_videos} | 用户 {world.n_users} | 创作者 {world.n_creators} | "
        f"主题 {world.n_topics} | 平台盲区主题 {[topic_name(t) for t in world.blind_topics]}")

    rng = np.random.default_rng(cfg.world.seed + 1)
    perm = rng.permutation(world.n_users)
    n_test = max(8, int(round(0.6 * world.n_users)))
    test_users = np.sort(perm[:n_test])
    train_users = np.sort(perm[n_test:])
    eval_users = train_users[: cfg.ea.eval_users]
    seeds = list(range(100, 100 + max(1, cfg.eval_seeds)))
    log(f"[划分] 训练用户 {len(train_users)}（其中 {len(eval_users)} 用于适应度）| 测试用户 {len(test_users)}")

    # ---------------- 基线 ----------------
    baselines = [
        ("随机", lambda: RandomPolicy(world)),
        ("热门", lambda: PopularityPolicy(world)),
        ("内容匹配", lambda: ContentPolicy(world)),
        ("MMR多样性", lambda: MMRPolicy(world, 0.55)),
    ]

    metrics: "OrderedDict[str, Dict[str, float]]" = OrderedDict()
    stds: "OrderedDict[str, Dict[str, float]]" = OrderedDict()
    curves: Dict[str, List[float]] = {}
    exposures: Dict[str, np.ndarray] = {}

    log("\n[基线] 在测试用户上评估 ...")
    for name, factory in baselines:
        m, sd, curve, exp = evaluate_policy(world, sim, factory, test_users, seeds)
        metrics[name], stds[name], curves[name], exposures[name] = m, sd, curve, exp
        log(f"  {name:8s} 参与度={m['engagement']:.3f} 健康度={m['health']:.3f} "
            f"公平性={m['fairness']:.3f} CTR={m['ctr']:.3f} 多样性={m['diversity']:.3f}")

    # ---------------- 进化算法 ----------------
    n_seg = max(1, int(cfg.ea.segments))
    seg_ids = None
    if n_seg > 1:
        seg_ids = kmeans_segments(world.interest_prior, n_seg, seed=cfg.world.seed)
        log(f"\n[分群] 将用户按兴趣先验聚为 {n_seg} 群，各群人数 {np.bincount(seg_ids).tolist()}")

    problem = PolicyProblem(world, sim, eval_users, cfg.ea, seg_ids=seg_ids)
    label = "进化策略"
    if n_seg > 1:
        label = f"进化策略-{n_seg}群"
    if cfg.ea.mode == "nsga2":
        label += "(NSGA-II)"

    log(f"\n[进化] 模式={cfg.ea.mode} 基因维度={problem.n_genes} 种群={cfg.ea.pop_size} 代数={cfg.ea.n_gen}")
    result: EvolutionResult = run_evolution(
        problem, cfg.ea,
        init_genes=_seed_genomes(problem.n_genes // len(GENE_NAMES)),
        logger=log,
    )

    train_metrics = problem.metrics_of(result.best.genes)
    m, sd, curve, exp = evaluate_policy(
        world, sim, lambda: problem.make_policy(result.best.genes, name=label), test_users, seeds
    )
    metrics[label], stds[label], curves[label], exposures[label] = m, sd, curve, exp
    log(f"  {label} 测试集：参与度={m['engagement']:.3f} 健康度={m['health']:.3f} "
        f"公平性={m['fairness']:.3f} CTR={m['ctr']:.3f} 多样性={m['diversity']:.3f}")
    log(f"  （训练集适应度={sum(cfg.ea.weights.get(k, 0) * train_metrics[k] for k in cfg.ea.weights):.4f}）")

    # ---------------- 消融：同预算随机搜索 ----------------
    if cfg.ablation:
        log("\n[消融] 同预算随机搜索对照 ...")
        rng_rs = np.random.default_rng(cfg.ea.seed + 123)
        best_g, best_f = None, -np.inf
        n_eval = cfg.ea.pop_size * cfg.ea.n_gen
        for _ in range(n_eval):
            g = rng_rs.random(problem.n_genes)
            f = problem.scalar_of(problem.evaluate(g))
            if f > best_f:
                best_f, best_g = f, g
        rs_label = "随机搜索(同预算)"
        m, sd, curve, exp = evaluate_policy(
            world, sim, lambda: problem.make_policy(best_g, name=rs_label), test_users, seeds
        )
        metrics[rs_label], stds[rs_label], curves[rs_label], exposures[rs_label] = m, sd, curve, exp
        log(f"  {rs_label} 测试集：参与度={m['engagement']:.3f} 健康度={m['health']:.3f} "
            f"公平性={m['fairness']:.3f}（训练适应度 {best_f:.4f}）")

    # ---------------- 保存结果 ----------------
    df = pd.DataFrame(metrics).T
    df_std = pd.DataFrame(stds).T
    df.to_csv(out_dir / "metrics.csv", encoding="utf-8-sig")
    df_std.to_csv(out_dir / "metrics_std.csv", encoding="utf-8-sig")
    pd.DataFrame(result.history).to_csv(out_dir / "history.csv", index=False, encoding="utf-8-sig")

    wlist = problem.decode(result.best.genes)
    with open(out_dir / "best_weights.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "policy": label,
                "mode": cfg.ea.mode,
                "test_metrics": m,
                "train_metrics": train_metrics,
                "segments": wlist,
                "fitness": float(-result.best.objs[0]) if cfg.ea.mode == "ga"
                else [float(-o) for o in result.best.objs],
            },
            f, ensure_ascii=False, indent=2,
        )

    pareto_rows = pareto_table(result.population, cfg.ea.objectives) if cfg.ea.mode == "nsga2" else []
    if pareto_rows:
        pd.DataFrame(pareto_rows).to_csv(out_dir / "pareto.csv", index=False, encoding="utf-8-sig")

    # ---------------- 图表 ----------------
    plot_convergence(result.history, out_dir / "fig_convergence.png")
    plot_metrics(metrics, KEY_METRICS, out_dir / "fig_metrics.png")
    plot_tradeoff(metrics, out_dir / "fig_tradeoff.png", pareto=pareto_rows or None)
    plot_entropy(curves, out_dir / "fig_entropy.png")
    plot_lorenz(exposures, out_dir / "fig_lorenz.png")

    # ---------------- 列表级 NSGA-II 小实验 ----------------
    slate_rows: List[dict] = []
    if cfg.slate_demo:
        log("\n[列表级进化] 对单个用户的推荐列表做多目标优化 ...")
        slate_rows = _slate_demo(world, cfg, test_users[0], out_dir)
        log(f"  得到 Pareto 列表 {len(slate_rows)} 条")

    # ---------------- 摘要 ----------------
    _write_summary(out_dir, cfg, world, metrics, stds, wlist, label, result,
                   test_users, train_users, pareto_rows, slate_rows, time.time() - t0)

    log(f"\n[完成] 用时 {time.time() - t0:.1f}s，结果已写入 {out_dir.resolve()}")
    return {
        "metrics": metrics,
        "std": stds,
        "history": result.history,
        "best": result.best,
        "weights": wlist,
        "pareto": pareto_rows,
        "slate": slate_rows,
    }


# --------------------------------------------------------------------------
def _slate_demo(world: World, cfg: Config, user: int, out_dir: Path) -> List[dict]:
    k = cfg.sim.slate_size
    prior_rel = (
        0.55 * world.interest_prior[user][world.topic]
        + 0.16 * world.quality
        + 0.12 * world.style_match[user]
        + 0.10 * world.freshness
    )
    rng = np.random.default_rng(cfg.world.seed + 99)
    top = np.argsort(-prior_rel)[: 90]
    extra = rng.choice(world.n_videos, size=90, replace=False)
    pool = np.unique(np.concatenate([top, extra]))

    problem = SlateProblem(world, user, pool, k)
    ea_cfg = replace(cfg.ea, mode="nsga2", pop_size=48, n_gen=35, mutation_rate=0.35)
    res = run_evolution(problem, ea_cfg)
    rows = pareto_table(res.population, problem.objective_names)
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "slate_pareto.csv", index=False, encoding="utf-8-sig")
        plot_slate_pareto(rows, out_dir / "fig_slate_pareto.png")
    return rows


def _md_table(df: pd.DataFrame) -> str:
    """不依赖 tabulate 的简易 markdown 表格。"""
    cols = list(df.columns)
    header = "| 策略 | " + " | ".join(cols) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    rows = [header, sep]
    for idx, row in df.iterrows():
        rows.append("| " + str(idx) + " | " + " | ".join(f"{v:.4f}" for v in row.values) + " |")
    return "\n".join(rows)


def _write_summary(out_dir, cfg, world, metrics, stds, wlist, label, result,
                   test_users, train_users, pareto_rows, slate_rows, elapsed) -> None:
    df = pd.DataFrame(metrics).T
    show = [k for k in ["ctr", "mean_watch_ratio", "mean_steps", "diversity", "coverage",
                        "interest_entropy_ratio", "creator_gini", "engagement", "health", "fairness"]]
    table = _md_table(df[show].round(4))
    blind = "、".join(topic_name(int(t)) for t in world.blind_topics)
    lines = [
        "# 进化算法短视频推荐模拟 · 实验摘要",
        "",
        f"- 视频数 {world.n_videos}，用户数 {world.n_users}，创作者 {world.n_creators}，主题数 {world.n_topics}",
        f"- 训练用户 {len(train_users)} / 测试用户 {len(test_users)}（测试用户不参与进化）",
        f"- 算法：{cfg.ea.mode.upper()}，种群 {cfg.ea.pop_size}，代数 {cfg.ea.n_gen}，基因维度 {len(result.best.genes)}",
        f"- 适应度权重：{cfg.ea.weights}",
        f"- 平台先验的系统性盲区主题：{blind}（算法不可见，仅用于分析）",
        f"- 总耗时：{elapsed:.1f}s",
        "",
        "## 测试集指标",
        "",
        table,
        "",
        "## 最优策略权重",
        "",
    ]
    for i, w in enumerate(wlist):
        tag = f"（第 {i} 群）" if len(wlist) > 1 else ""
        lines.append(f"- {tag}" + "，".join(f"{k}={v:.3f}" for k, v in w.items()))
    if pareto_rows:
        lines += ["", f"## Pareto 前沿", "", f"共 {len(pareto_rows)} 个非支配解，详见 `pareto.csv`。"]
    if slate_rows:
        best = max(slate_rows, key=lambda r: r["relevance"])
        lines += [
            "",
            "## 列表级多目标优化",
            "",
            f"单用户 Pareto 列表 {len(slate_rows)} 条；相关性最高的列表："
            f"相关性={best['relevance']:.3f}，多样性={best['diversity']:.3f}，长尾度={best['long_tail']:.3f}。",
        ]
    lines += [
        "",
        "> 说明：本实验为纯模拟，绝对数值不代表真实业务水平；结论应看策略之间的相对差异。",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
