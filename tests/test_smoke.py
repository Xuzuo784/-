"""冒烟测试：不依赖 pytest，直接 `python -m unittest discover -s tests`。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evo_rec.config import Config, EAConfig, SimConfig, WorldConfig  # noqa: E402
from evo_rec.ea import PolicyProblem, SlateProblem, run_evolution  # noqa: E402
from evo_rec.metrics import gini, summarize  # noqa: E402
from evo_rec.policies import (  # noqa: E402
    ContentPolicy,
    MMRPolicy,
    PopularityPolicy,
    RandomPolicy,
    genome_to_weights,
)
from evo_rec.simulator import Simulator  # noqa: E402
from evo_rec.world import World  # noqa: E402


def small_world() -> World:
    cfg = WorldConfig(n_topics=6, n_videos=120, n_users=40, n_creators=15, style_dim=4, seed=3)
    return World.build(cfg)


class TestWorld(unittest.TestCase):
    def setUp(self):
        self.w = small_world()

    def test_shapes(self):
        w = self.w
        self.assertEqual(w.topic.shape, (120,))
        self.assertEqual(w.interest.shape, (40, 6))
        self.assertEqual(w.item_sim.shape, (120, 120))
        self.assertTrue(np.allclose(w.interest.sum(axis=1), 1.0))
        self.assertTrue(np.allclose(w.interest_prior.sum(axis=1), 1.0))

    def test_blind_topics_underestimated(self):
        w = self.w
        blind = w.blind_topics
        prior_mass = w.interest_prior[:, blind].sum(axis=1).mean()
        true_mass = w.interest[:, blind].sum(axis=1).mean()
        self.assertLess(prior_mass, true_mass)

    def test_relevance_in_range(self):
        rel = self.w.true_relevance(0, np.arange(20))
        self.assertTrue(np.all(rel >= 0.0) and np.all(rel <= 1.0))


class TestSimulator(unittest.TestCase):
    def setUp(self):
        self.w = small_world()
        self.sim = Simulator(self.w, SimConfig(sessions=2, max_steps=4, slate_size=5))
        self.users = np.arange(12)

    def test_policies_produce_valid_metrics(self):
        for cls in (RandomPolicy, PopularityPolicy, ContentPolicy, MMRPolicy):
            stats = self.sim.rollout(cls(self.w), self.users, eval_seed=1)
            m = summarize(stats, self.w)
            self.assertGreaterEqual(m["ctr"], 0.0)
            self.assertLessEqual(m["ctr"], 1.0)
            self.assertGreaterEqual(m["interest_entropy_ratio"], 0.0)
            self.assertLessEqual(m["interest_entropy_ratio"], 1.0)
            self.assertGreater(m["impressions"], 0.0)

    def test_diversity_reduces_cocoon(self):
        """多样性策略应比纯内容策略保留更多兴趣熵。"""
        content = summarize(self.sim.rollout(ContentPolicy(self.w), self.users, eval_seed=2), self.w)
        mmr = summarize(self.sim.rollout(MMRPolicy(self.w, 0.8), self.users, eval_seed=2), self.w)
        self.assertGreaterEqual(mmr["interest_entropy_ratio"], content["interest_entropy_ratio"])

    def test_gini(self):
        self.assertAlmostEqual(gini(np.ones(10)), 0.0, places=6)
        self.assertGreater(gini(np.array([0, 0, 0, 100])), 0.5)


class TestEvolution(unittest.TestCase):
    def test_ga_runs_and_improves(self):
        w = small_world()
        sim = Simulator(w, SimConfig(sessions=1, max_steps=3, slate_size=4))
        cfg = EAConfig(mode="ga", pop_size=6, n_gen=3, eval_users=8, eval_sessions=1, eval_seed=1)
        problem = PolicyProblem(w, sim, np.arange(12, 20), cfg)
        res = run_evolution(problem, cfg)
        self.assertEqual(len(res.population), cfg.pop_size)
        self.assertEqual(len(res.history), cfg.n_gen + 1)
        self.assertTrue(np.isfinite(res.best.objs[0]))
        self.assertGreaterEqual(-res.best.objs[0], min(-i.objs[0] for i in res.population) - 1e-9)
        weights = problem.decode(res.best.genes)[0]
        self.assertAlmostEqual(sum(weights[k] for k in ["rel", "pop", "fresh", "nov", "fair", "rand"]), 1.0)

    def test_nsga2_front(self):
        w = small_world()
        sim = Simulator(w, SimConfig(sessions=1, max_steps=2, slate_size=4))
        cfg = EAConfig(mode="nsga2", pop_size=8, n_gen=2, eval_users=8, eval_sessions=1, eval_seed=1)
        problem = PolicyProblem(w, sim, np.arange(12, 20), cfg)
        res = run_evolution(problem, cfg)
        self.assertTrue(all(len(i.objs) == 3 for i in res.population))
        self.assertTrue(any(i.rank == 0 for i in res.population))
        self.assertTrue(np.isfinite(res.history[-1]["best_fitness"]))

    def test_slate_problem(self):
        w = small_world()
        pool = np.arange(40)
        p = SlateProblem(w, 0, pool, 5)
        rng = np.random.default_rng(0)
        g = p.sample(rng)
        self.assertEqual(len(np.unique(g)), 5)
        objs = p.evaluate(g)
        self.assertEqual(len(objs), 3)
        c1, c2 = p.crossover(g, p.sample(rng), rng, 15, 1.0)
        self.assertEqual(len(np.unique(c1)), 5)
        self.assertEqual(len(np.unique(c2)), 5)

    def test_config_roundtrip(self):
        import tempfile
        cfg = Config()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cfg.json"
            cfg.save(path)
            loaded = Config.load(path)
            self.assertEqual(loaded.world.n_videos, cfg.world.n_videos)
            self.assertEqual(loaded.ea.weights, cfg.ea.weights)


if __name__ == "__main__":
    unittest.main(verbosity=2)
