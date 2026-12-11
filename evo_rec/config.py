"""全局配置。

所有实验可调参数集中在此，方便做消融实验时只改一处。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict


@dataclass
class WorldConfig:
    """虚拟平台的数据规模与数据生成参数。"""

    n_topics: int = 10          # 内容主题数
    n_videos: int = 900         # 短视频库存
    n_users: int = 240          # 用户数
    n_creators: int = 60        # 创作者数（用于曝光公平性）
    style_dim: int = 8          # 视频风格向量维度
    blind_spots: int = 2        # 平台先验系统性低估的主题数（制造探索价值）
    prior_noise: float = 0.15   # 平台兴趣先验的噪声
    seed: int = 2026


@dataclass
class SimConfig:
    """用户行为模拟器参数（点击 / 观看 / 兴趣漂移 / 会话退出）。"""

    slate_size: int = 8             # 每次下发的视频数
    sessions: int = 4               # 每个用户模拟的会话数
    max_steps: int = 10             # 单个会话最多翻多少屏
    position_decay: float = 0.35    # 位置偏置：pos = 1/(1+decay*rank)

    ctr_center: float = 0.33        # 点击率 S 曲线的中心
    ctr_slope: float = 8.0          # 点击率 S 曲线的斜率

    watch_base: float = 0.12        # 完成度基线
    watch_gain: float = 0.95        # 完成度增益
    watch_slope: float = 6.0        # 完成度 S 曲线斜率
    watch_noise: float = 0.08       # 完成度噪声

    fatigue_tau: float = 2.5        # 同一会话内同主题疲劳的衰减常数
    interest_lr: float = 0.18       # 观看后兴趣更新的学习率
    cocoon_damping: float = 0.5     # 信息茧房易感系数（抑制兴趣漂移）
    novelty_bonus: float = 0.16     # 好奇心带来的跨会话新颖度奖励
    recent_decay: float = 0.55      # 跨会话"最近看过"记忆的衰减

    like_threshold: float = 0.55
    like_gain: float = 6.0
    like_prob: float = 0.55         # 完播后点赞概率上限

    continue_base: float = 0.75     # 会话继续概率基线
    continue_gain: float = 1.3      # 满意度对继续概率的影响
    continue_min: float = 0.20
    continue_max: float = 0.95

    model_lr: float = 0.25          # 推荐侧在线兴趣估计的学习率
    model_min_watch: float = 0.20   # 低于该完成度视为弱信号
    history_len: int = 20           # 新颖度计算用的历史窗口


@dataclass
class EAConfig:
    """进化算法超参数。"""

    mode: str = "ga"                          # "ga" 单目标 | "nsga2" 多目标
    pop_size: int = 28
    n_gen: int = 22
    crossover_rate: float = 0.9
    eta_c: float = 15.0                       # SBX 分布指数
    mutation_rate: float = 0.15               # 每个基因的变异概率
    eta_m: float = 20.0                       # 多项式变异指数
    tournament_size: int = 3
    elitism: int = 2

    eval_users: int = 24                      # 适应度评估用的训练用户数
    eval_sessions: int = 3                    # 适应度评估的会话数
    eval_seed: int = 11                       # 固定随机数（common random numbers）
    segments: int = 1                         # >1 时进化为分群策略（每组独立权重）

    objectives: tuple = ("engagement", "health", "fairness")
    weights: Dict[str, float] = field(
        default_factory=lambda: {"engagement": 1.0, "health": 0.15, "fairness": 0.05}
    )
    seed: int = 7


@dataclass
class Config:
    world: WorldConfig = field(default_factory=WorldConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    ea: EAConfig = field(default_factory=EAConfig)
    out_dir: str = "results"
    eval_seeds: int = 1          # 测试集评估重复次数（>1 可得到标准差）
    slate_demo: bool = True      # 是否额外跑"列表级 NSGA-II"小实验
    ablation: bool = False       # 是否跑"同预算随机搜索"消融对照

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            world=WorldConfig(**raw["world"]),
            sim=SimConfig(**raw["sim"]),
            ea=EAConfig(**raw["ea"]),
            out_dir=raw.get("out_dir", "results"),
            eval_seeds=raw.get("eval_seeds", 1),
            slate_demo=raw.get("slate_demo", True),
            ablation=raw.get("ablation", False),
        )


def quick_config() -> Config:
    """冒烟测试用的小配置。"""
    cfg = Config()
    cfg.world.n_videos = 300
    cfg.world.n_users = 80
    cfg.ea.pop_size = 10
    cfg.ea.n_gen = 5
    cfg.ea.eval_users = 12
    cfg.sim.sessions = 2
    cfg.ea.eval_sessions = 2
    return cfg
