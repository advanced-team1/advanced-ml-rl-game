import unittest

from haunted.environment import Action, State, StepResult
from haunted.evaluation import evaluate


class ScriptedEnvironment:
    def reset(self, *, seed):
        self.seed = seed
        self.steps = 0
        return State((0, 0))

    def step(self, action):
        self.steps += 1
        state = State((0, self.steps))
        if self.steps == 2:
            if self.seed == 1:
                return StepResult(state, reward=5.0, terminated=True, success=True)
            return StepResult(state, reward=0.0, truncated=True)
        return StepResult(state, reward=-1.0)


def go_right(state, rng):
    return Action.RIGHT


class EvaluationTests(unittest.TestCase):
    def test_reports_reward_success_and_truncation_separately(self):
        result = evaluate(ScriptedEnvironment(), go_right, seeds=[1, 2], max_steps=2)
        self.assertEqual(result.mean_return, 1.5)
        self.assertEqual(result.success_rate, 0.5)
        success, timeout = result.episodes
        self.assertEqual(success.episode_return, 4.0)
        self.assertTrue(success.terminated)
        self.assertFalse(success.truncated)
        self.assertEqual(timeout.episode_return, -1.0)
        self.assertFalse(timeout.terminated)
        self.assertTrue(timeout.truncated)
        self.assertEqual(timeout.steps, 2)

    def test_requires_distinct_episode_seeds(self):
        for seeds in ([], [1, 1]):
            with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, "distinct"):
                evaluate(ScriptedEnvironment(), go_right, seeds=seeds, max_steps=2)

    def test_fails_if_environment_does_not_signal_cap(self):
        with self.assertRaisesRegex(RuntimeError, "at max_steps"):
            evaluate(ScriptedEnvironment(), go_right, seeds=[1], max_steps=1)


if __name__ == "__main__":
    unittest.main()
