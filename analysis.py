"""补充实验脚本：长期效应（会话数消融）与策略对比。

用法:
    python analysis.py                       # 使用 results/config.json 的配置
    python analysis.py --horizons 1 2 4 8 12
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evo_rec.config import Config
from evo_rec.experiment import evaluate_policy
from evo_rec.policies import (
    ContentPolicy,
    MMRPolicy,
    PopularityPolicy,
    RandomPolicy,
    WeightedPolicy,
)
from evo_rec.plots import plot_horizon
from evo_rec.simulator import Simulator
from evo_rec.world import World

METRICS = ["engagement", "health", "fairness", "ctr", "diversity", "interest_entropy_ratio"]


def build_policies(world: World, weight_path: Path):
    policies = {
        "热门": lambda: PopularityPolicy(world),
        "内容匹配": lambda: ContentPolicy(world),
        "MMR多样性": lambda: MMRPolicy(world, 0.55),
    }
    if weight_path.exists():
        best = json.loads(weight_path.read_text(encoding="utf-8"))
        seg = best["segments"][0]
        policies["进化策略"] = lambda: WeightedPolicy(world, seg, name="进化策略")
    return policies


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="results/config.json")
    p.add_argument("--weights", default="results/best_weights.json")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)

    cfg = Config.load(args.config)
    world = World.build(cfg.world)
    sim = Simulator(world, cfg.sim)
    policies = build_policies(world, Path(args.weights))

    # 与主实验一致的划分
    rng = np.random.default_rng(cfg.world.seed + 1)
    perm = rng.permutation(world.n_users)
    n_test = max(8, int(round(0.6 * world.n_users)))
    test_users = np.sort(perm[:n_test])

    rows = []
    for name, factory in policies.items():
        for h in args.horizons:
            m, _, _, _ = evaluate_policy(world, sim, factory, test_users, [100], sessions=h)
            rows.append({"policy": name, "sessions": h, **{k: m[k] for k in METRICS}})
            print(f"{name:8s} sessions={h:2d} 参与度={m['engagement']:.3f} "
                  f"健康度={m['health']:.3f} 公平性={m['fairness']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "horizon.csv", index=False, encoding="utf-8-sig")
    plot_horizon(df, out / "fig_horizon.png")
    print(f"已写入 {out / 'horizon.csv'} 与 {out / 'fig_horizon.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
