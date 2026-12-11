from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from haunted.agents.q_learning import QLearningAgent, QLearningHyperparameters
from haunted.config import load_config
from haunted.environment import Action, State, StepResult
from haunted.evaluation import evaluate
from haunted.training import run_q_learning_experiment

BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.json"


class ToyGridEnvironment:
    """Minimal environment matching the Environment contract for testing Q-Learning."""

    def reset(self, *, seed: int) -> State:
        self.pos = (0, 0)
        self.steps = 0
        return State(self.pos)

    def step(self, action: Action) -> StepResult:
        self.steps += 1
        r, c = self.pos
        dr, dc = action.value
        nr, nc = max(0, min(1, r + dr)), max(0, min(1, c + dc))
        self.pos = (nr, nc)
        state = State(self.pos)

        if self.pos == (1, 1):
            return StepResult(state, reward=10.0, terminated=True, success=True)
        if self.steps >= 10:
            return StepResult(state, reward=-1.0, truncated=True)
        return StepResult(state, reward=-1.0)


class QLearningTests(unittest.TestCase):
    def test_q_learning_learns_optimal_path_and_saves_policy(self):
        config = load_config(BASE_CONFIG)
        params = QLearningHyperparameters(episodes_per_seed=50)

        with TemporaryDirectory() as tmpdir:
            train_res, eval_res = run_q_learning_experiment(
                lambda _cfg: ToyGridEnvironment(),
                config,
                artifacts_dir=tmpdir,
                params=params,
            )

            self.assertEqual(eval_res.success_rate, 1.0)
            self.assertGreater(train_res.training_seconds, 0.0)

            policy_file = Path(tmpdir) / "q_learning_policy.json"
            self.assertTrue(policy_file.exists())

            reloaded = QLearningAgent.load(policy_file)
            reloaded_eval = evaluate(
                ToyGridEnvironment(),
                reloaded,
                seeds=config.evaluation.pilot_seeds,
                max_steps=config.max_steps,
            )
            self.assertEqual(reloaded_eval.success_rate, 1.0)


if __name__ == "__main__":
    unittest.main()