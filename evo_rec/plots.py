"""可视化输出。

matplotlib 为可选依赖：未安装时自动跳过绘图，实验照常完成。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

try:  # pragma: no cover
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    HAS_MPL = True
except Exception:  # pragma: no cover
    HAS_MPL = False


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_convergence(history, path: Path, title: str = "进化过程收敛曲线") -> None:
    if not HAS_MPL:
        return
    gen = [h["generation"] for h in history]
    best = [h["best_fitness"] for h in history]
    mean = [h["mean_fitness"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gen, best, marker="o", ms=3, label="最优个体")
    ax.plot(gen, mean, marker="s", ms=3, alpha=0.7, label="种群均值")
    ax.set_xlabel("代数 generation")
    ax.set_ylabel("适应度")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, path)


def plot_metrics(metrics: Dict[str, Dict[str, float]], keys: List[str], path: Path) -> None:
    if not HAS_MPL:
        return
    names = list(metrics.keys())
    n = len(keys)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    labels = {
        "ctr": "点击率 CTR",
        "mean_watch_ratio": "平均观看完成度",
        "mean_steps": "会话平均翻屏数",
        "diversity": "列表主题多样性",
        "coverage": "库存覆盖率",
        "interest_entropy_ratio": "兴趣熵保留率",
        "creator_gini": "创作者曝光基尼",
        "fairness": "公平性",
        "engagement": "参与度",
        "health": "长期健康度",
        "novelty": "新颖度",
        "watch_per_impression": "每次曝光观看时长(s)",
    }
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(names), 2)))
    for ax, key in zip(axes, keys):
        vals = [metrics[nm].get(key, np.nan) for nm in names]
        ax.bar(range(len(names)), vals, color=colors[: len(names)])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
        ax.set_title(labels.get(key, key), fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("不同推荐策略的指标对比", fontsize=13)
    _save(fig, path)


def plot_tradeoff(metrics: Dict[str, Dict[str, float]], path: Path,
                  pareto: List[dict] | None = None) -> None:
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5))
    if pareto:
        ax.scatter([p["health"] for p in pareto], [p["engagement"] for p in pareto],
                   s=28, c="#bbbbbb", label="NSGA-II Pareto 前沿", zorder=1)
    for name, m in metrics.items():
        ax.scatter(m["health"], m["engagement"], s=90, zorder=2,
                   label=f"{name} (公平性 {m['fairness']:.2f})")
        ax.annotate(name, (m["health"], m["engagement"]), textcoords="offset points",
                    xytext=(5, 5), fontsize=8)
    ax.set_xlabel("长期健康度（兴趣熵保留率）")
    ax.set_ylabel("短期参与度")
    ax.set_title("参与度—长期健康度的权衡")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    _save(fig, path)


def plot_entropy(curves: Dict[str, List[float]], path: Path) -> None:
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, curve in curves.items():
        ax.plot(range(1, len(curve) + 1), curve, marker="o", ms=4, label=name)
    ax.set_xlabel("会话序号")
    ax.set_ylabel("用户兴趣熵")
    ax.set_title("兴趣熵随会话的演化（下降 = 信息茧房）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_lorenz(exposures: Dict[str, np.ndarray], path: Path) -> None:
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, exp in exposures.items():
        x = np.sort(np.asarray(exp, dtype=float))
        if x.sum() <= 0:
            continue
        cum = np.cumsum(x) / x.sum()
        ax.plot(np.linspace(0, 1, len(x) + 1), np.concatenate([[0], cum]), label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="完全平均")
    ax.set_xlabel("创作者累计占比")
    ax.set_ylabel("曝光累计占比")
    ax.set_title("创作者曝光洛伦兹曲线")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_slate_pareto(rows: List[dict], path: Path) -> None:
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(6, 4.6))
    rel = [r["relevance"] for r in rows]
    div = [r["diversity"] for r in rows]
    lt = [r["long_tail"] for r in rows]
    sc = ax.scatter(div, rel, c=lt, cmap="viridis", s=45)
    fig.colorbar(sc, ax=ax, label="长尾度")
    ax.set_xlabel("主题多样性")
    ax.set_ylabel("预估相关性")
    ax.set_title("单条推荐列表的 Pareto 前沿（列表级 NSGA-II）")
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_horizon(df, path: Path) -> None:
    """会话数（长期视野）消融：健康度与参与度随会话数的变化。"""
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for name, g in df.groupby("policy", sort=False):
        g = g.sort_values("sessions")
        axes[0].plot(g["sessions"], g["health"], marker="o", ms=4, label=name)
        axes[1].plot(g["sessions"], g["engagement"], marker="o", ms=4, label=name)
    axes[0].set_xlabel("模拟会话数")
    axes[0].set_ylabel("兴趣熵保留率")
    axes[0].set_title("长期健康度随会话数下降（信息茧房累积）")
    axes[1].set_xlabel("模拟会话数")
    axes[1].set_ylabel("参与度")
    axes[1].set_title("参与度随会话数的变化")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    _save(fig, path)
