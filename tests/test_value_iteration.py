"""Value Iteration checks (Phase 2, Member 2)."""

from pathlib import Path
import tempfile
import unittest

from haunted.agents.value_iteration import (
    ACTIONS,
    load_policy,
    save_result,
    value_iteration,
)
from haunted.config import load_config
from haunted.environment import Action, HauntedHouseEnv, State
from haunted.planner import HauntedPlanner

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "base.json"


class ValueIterationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(CONFIG_PATH)
        cls.result = value_iteration(cls.config, gamma=0.99, theta=1e-8)
        cls.planner = HauntedPlanner(cls.config)

    def test_converges_and_residuals_end_below_theta(self):
        self.assertLess(self.result.residuals[-1], self.result.theta)
        self.assertEqual(self.result.sweeps, len(self.result.residuals))

    def test_undiscounted_start_value_is_best_route_return(self):
        undiscounted = value_iteration(self.config, gamma=1.0)
        self.assertAlmostEqual(undiscounted.values[self.planner.initial_state], 116.0)

    def test_policy_is_greedy_wrt_values(self):
        gamma = self.result.gamma
        for state, action in self.result.policy.items():
            if self.planner.is_terminal(state):
                continue
            q = {}
            for a in ACTIONS:
                (t,) = self.planner.transitions(state, a)
                q[a] = t.result.reward + gamma * self.result.values[t.result.state]
            self.assertAlmostEqual(q[action], max(q.values()))

    def test_policy_wins_in_real_environment(self):
        env = HauntedHouseEnv(self.config)
        for seed in self.config.evaluation.training_seeds + self.config.evaluation.pilot_seeds:
            state, total, outcome = env.reset(seed=seed), 0.0, None
            for _ in range(self.config.max_steps):
                outcome = env.step(self.result.policy[state])
                total += outcome.reward
                state = outcome.state
                if outcome.terminated or outcome.truncated:
                    break
            self.assertTrue(outcome.success)
            self.assertEqual(total, 116.0)

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_result(self.result, self.config, Path(tmp))
            self.assertTrue((Path(tmp) / "training_log.json").exists())
            self.assertEqual(load_policy(Path(tmp) / "policy.json"), self.result.policy)

    def test_rejects_bad_hyperparameters(self):
        with self.assertRaises(ValueError):
            value_iteration(self.config, gamma=0.0)
        with self.assertRaises(ValueError):
            value_iteration(self.config, theta=0)


if __name__ == "__main__":
    unittest.main()
