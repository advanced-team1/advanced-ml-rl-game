"""Check that the planner transitions match HauntedHouseEnv (Phase 1, Member 2)."""

from pathlib import Path
from random import Random
import unittest

from haunted.config import load_config
from haunted.environment import Action, HauntedHouseEnv
from haunted.planner import HauntedPlanner

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "base.json"
ROUTE = [Action.DOWN] * 4 + [Action.UP] * 2 + [Action.RIGHT] * 6 + [Action.UP] * 2


def same_outcome(a, b) -> bool:
    return (
        a.state == b.state
        and a.reward == b.reward
        and a.terminated == b.terminated
        and a.success == b.success
    )


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(CONFIG_PATH)
        cls.env = HauntedHouseEnv(cls.config)
        cls.planner = HauntedPlanner(cls.config)

    def test_probabilities_sum_to_one(self):
        for state in self.planner.states():
            for action in Action:
                total = sum(t.probability for t in self.planner.transitions(state, action))
                self.assertAlmostEqual(total, 1.0)

    def test_state_space_is_closed(self):
        known = set(self.planner.states())
        for state in known:
            for action in Action:
                for t in self.planner.transitions(state, action):
                    self.assertIn(t.result.state, known)

    def test_every_state_action_matches_environment_rules(self):
        checked = 0
        for state in self.planner.states():
            if self.planner.is_terminal(state):
                continue
            for action in Action:
                (planned,) = self.planner.transitions(state, action)
                actual = self.env.resolve_action(state, action)
                self.assertTrue(
                    same_outcome(planned.result, actual),
                    f"mismatch at {state} {action}: {planned.result} vs {actual}",
                )
                checked += 1
        self.assertGreater(checked, 0)

    def test_terminal_states_are_absorbing(self):
        terminals = [s for s in self.planner.states() if self.planner.is_terminal(s)]
        self.assertTrue(terminals)
        for state in terminals:
            for action in Action:
                (t,) = self.planner.transitions(state, action)
                self.assertEqual(t.result.state, state)
                self.assertEqual(t.result.reward, 0.0)
                self.assertTrue(t.result.terminated)
                self.assertEqual(t.result.success, self.planner.is_success(state))

    def test_random_rollouts_match_step(self):
        """Run the real env.step() and compare every step with the planner."""
        for seed in range(300):
            rng = Random(seed)
            state = self.env.reset(seed=seed)
            for step_number in range(1, self.config.max_steps + 1):
                action = rng.choice(list(Action))
                (planned,) = self.planner.transitions(state, action)
                actual = self.env.step(action)
                self.assertTrue(same_outcome(planned.result, actual))
                self.assertEqual(actual.truncated, step_number == self.config.max_steps and not actual.terminated)
                state = actual.state
                if actual.terminated or actual.truncated:
                    break

    def test_readme_route_gives_116(self):
        state, total = self.planner.initial_state, 0.0
        for action in ROUTE:
            (t,) = self.planner.transitions(state, action)
            total += t.result.reward
            state = t.result.state
        self.assertTrue(t.result.success)
        self.assertEqual(total, 116.0)

    def test_value_iteration_sanity(self):
        """Tiny undiscounted VI on the planner finds the same best return, 116."""
        states = self.planner.states()
        value = {s: 0.0 for s in states}
        for _ in range(200):
            delta = 0.0
            for s in states:
                if self.planner.is_terminal(s):
                    continue
                best = max(
                    sum(t.probability * (t.result.reward + value[t.result.state])
                        for t in self.planner.transitions(s, a))
                    for a in Action
                )
                delta = max(delta, abs(best - value[s]))
                value[s] = best
            if delta < 1e-9:
                break
        self.assertAlmostEqual(value[self.planner.initial_state], 116.0)


if __name__ == "__main__":
    unittest.main()
