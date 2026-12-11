"""命令行入口。

示例:
    python run_sim.py                        # 默认：GA 单目标，约 1 分钟
    python run_sim.py --mode nsga2           # 多目标 Pareto 搜索
    python run_sim.py --quick                # 冒烟测试
    python run_sim.py --segments 3           # 分群进化策略（21 维基因）
    python run_sim.py --ablation             # 增加同预算随机搜索对照

该脚本不依赖当前工作目录，可以在任意路径下用绝对路径运行。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _setup_console() -> None:
    """Windows 控制台默认是 GBK，切到 UTF-8 以免中文输出乱码/报错。"""
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _check_deps() -> bool:
    missing = []
    for mod in ("numpy", "pandas"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print("缺少依赖：" + ", ".join(missing))
        print("请先安装：pip install -r requirements.txt")
        return False
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("提示：未安装 matplotlib，实验照常运行，但不会生成图片。")
        print("     如需图表：pip install matplotlib")
    return True


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="基于进化算法的短视频推荐模拟")
    p.add_argument("--mode", choices=["ga", "nsga2"], default="ga", help="单目标 GA 或多目标 NSGA-II")
    p.add_argument("--quick", action="store_true", help="小规模冒烟测试")
    p.add_argument("--seed", type=int, default=None, help="世界随机种子")
    p.add_argument("--users", type=int, default=None, help="用户数")
    p.add_argument("--videos", type=int, default=None, help="视频数")
    p.add_argument("--topics", type=int, default=None, help="主题数")
    p.add_argument("--pop", type=int, default=None, help="种群大小")
    p.add_argument("--gens", type=int, default=None, help="进化代数")
    p.add_argument("--segments", type=int, default=None, help="分群数（>1 启用分群进化）")
    p.add_argument("--eval-seeds", type=int, default=None, help="测试集评估重复次数")
    p.add_argument("--sessions", type=int, default=None, help="每个用户的模拟会话数")
    p.add_argument("--out", type=str, default=None, help="结果目录")
    p.add_argument("--no-slate", action="store_true", help="跳过列表级 NSGA-II 小实验")
    p.add_argument("--ablation", action="store_true", help="增加同预算随机搜索对照")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    _setup_console()
    args = parse_args(argv)

    if not _check_deps():
        return 1

    from evo_rec.config import Config, quick_config
    from evo_rec.experiment import run_experiment

    cfg: Config = quick_config() if args.quick else Config()

    if args.mode:
        cfg.ea.mode = args.mode
    if args.seed is not None:
        cfg.world.seed = args.seed
        cfg.ea.seed = args.seed + 1
    if args.users is not None:
        cfg.world.n_users = args.users
    if args.videos is not None:
        cfg.world.n_videos = args.videos
    if args.topics is not None:
        cfg.world.n_topics = args.topics
    if args.pop is not None:
        cfg.ea.pop_size = args.pop
    if args.gens is not None:
        cfg.ea.n_gen = args.gens
    if args.segments is not None:
        cfg.ea.segments = args.segments
    if args.eval_seeds is not None:
        cfg.eval_seeds = args.eval_seeds
    if args.sessions is not None:
        cfg.sim.sessions = args.sessions
        cfg.ea.eval_sessions = max(2, args.sessions - 1)
    if args.out is not None:
        cfg.out_dir = args.out
    if args.no_slate:
        cfg.slate_demo = False
    cfg.ablation = bool(args.ablation)

    try:
        res = run_experiment(cfg, verbose=not args.quiet)
    except KeyboardInterrupt:
        print("\n已中断。")
        return 130

    import pandas as pd

    df = pd.DataFrame(res["metrics"]).T
    cols = ["ctr", "mean_watch_ratio", "diversity", "coverage",
            "interest_entropy_ratio", "creator_gini", "engagement", "health", "fairness"]
    print("\n测试集表现：")
    print(df[cols].round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
