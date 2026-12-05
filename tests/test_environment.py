from dataclasses import replace
from pathlib import Path
import unittest

from haunted.config import load_config
from haunted.environment import Action, HauntedHouseEnv, State, StepResult


BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.json"


class HauntedHouseEnvTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(BASE_CONFIG)
        self.env = HauntedHouseEnv(self.config)

    def test_seeded_reset_restores_the_start_and_uncollected_key(self):
        start = State((1, 1))
        self.assertEqual(self.env.reset(seed=101), start)
        for _ in range(4):
            key = self.env.step(Action.DOWN)
        self.assertEqual(key, StepResult(State((5, 1), collected_mask=1), 29))

        self.env.step(Action.UP)
        revisit = self.env.step(Action.DOWN)
        self.assertEqual(revisit, StepResult(key.state, -1))

        self.assertEqual(self.env.reset(seed=101), start)
        for _ in range(4):
            replayed_key = self.env.step(Action.DOWN)
        self.assertEqual(replayed_key, key)

    def test_wall_and_locked_exit_block_movement(self):
        start = self.env.reset(seed=101)
        self.assertEqual(self.env.step(Action.UP), StepResult(start, -11))

        route = [Action.DOWN] * 2 + [Action.RIGHT] * 6 + [Action.UP]
        for action in route:
            self.env.step(action)
        locked_exit = self.env.step(Action.UP)
        self.assertEqual(locked_exit, StepResult(State((2, 7)), -11))
        self.assertEqual(self.env.step(Action.DOWN), StepResult(State((3, 7)), -1))

    def test_key_route_succeeds_on_the_last_allowed_action(self):
        route = [Action.DOWN] * 4 + [Action.UP] * 2 + [Action.RIGHT] * 6 + [Action.UP] * 2
        env = HauntedHouseEnv(replace(self.config, max_steps=len(route)))
        env.reset(seed=101)
        outcomes = [env.step(action) for action in route]
        self.assertEqual(
            outcomes[-1],
            StepResult(State((1, 7), collected_mask=1), 99, terminated=True, success=True),
        )
        self.assertEqual(sum(result.reward for result in outcomes), 116)
        with self.assertRaisesRegex(RuntimeError, "reset"):
            env.step(Action.LEFT)

    def test_ghost_collision_terminates_with_failure(self):
        route = [Action.DOWN] * 2 + [Action.RIGHT] * 4 + [Action.DOWN]
        env = HauntedHouseEnv(replace(self.config, max_steps=len(route)))
        env.reset(seed=101)
        for action in route:
            outcome = env.step(action)
        self.assertEqual(outcome, StepResult(State((4, 5)), -31, terminated=True))

    def test_cap_counts_blocked_actions_and_requires_reset(self):
        env = HauntedHouseEnv(replace(self.config, max_steps=2))
        with self.assertRaisesRegex(RuntimeError, "reset"):
            env.step(Action.UP)

        start = env.reset(seed=101)
        self.assertEqual(env.step(Action.UP), StepResult(start, -11))
        self.assertEqual(env.step(Action.UP), StepResult(start, -11, truncated=True))
        with self.assertRaisesRegex(RuntimeError, "reset"):
            env.step(Action.UP)

        self.assertEqual(env.reset(seed=101), start)
        self.assertEqual(env.step(Action.UP), StepResult(start, -11))

    def test_shared_rule_uses_the_supplied_state_and_leaves_the_episode_intact(self):
        env = HauntedHouseEnv(replace(self.config, max_steps=1))
        start = env.reset(seed=101)
        above_key = State((4, 1))
        self.assertEqual(
            env.resolve_action(above_key, Action.DOWN),
            StepResult(State((5, 1), collected_mask=1), 29),
        )
        self.assertEqual(env.step(Action.UP), StepResult(start, -11, truncated=True))


if __name__ == "__main__":
    unittest.main()
