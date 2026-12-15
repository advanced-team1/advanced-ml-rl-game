"""Manual and frozen-policy episodes for the game viewer."""

from pathlib import Path
from random import Random

from .agents import Policy
from .comparison import load_frozen_policy, load_plan
from .environment import Action, Environment, StepResult


POLICY_FILES = {
    "value-iteration": Path("artifacts/value_iteration_policy.json"),
    "q-learning": Path("artifacts/q_learning_policy.json"),
    "reinforce": Path("artifacts/reinforce_diagnosis/success_then_return-seed-101-policy.json"),
}
AGENT_LABELS = {
    "manual": "Keyboard",
    "value-iteration": "Value Iteration",
    "q-learning": "Q-learning",
    "reinforce": "REINFORCE",
}


def load_replay_policy(agent: str, path: Path | None = None) -> Policy:
    """Load a saved policy using the same action rule as shared evaluation."""
    policy_path = path or POLICY_FILES[agent]
    if agent == "reinforce" and policy_path.resolve() == POLICY_FILES[agent].resolve():
        plan = load_plan(Path("experiments/plan_reinforce_success.json"))
    else:
        plan_path = Path("experiments/plan.json")
        plan = load_plan(plan_path if plan_path.is_file() else None)
    return load_frozen_policy(agent.replace("-", "_"), policy_path, plan)


class DemoSession:
    """Drive the shared environment and retain the information shown in the viewer."""

    def __init__(self, env: Environment, seed: int, policy: Policy | None = None) -> None:
        self._env = env
        self._seed = seed
        self._policy = policy
        self.reset()

    @property
    def finished(self) -> bool:
        return self.outcome is not None and (self.outcome.terminated or self.outcome.truncated)

    def reset(self) -> None:
        self.state = self._env.reset(seed=self._seed)
        self.outcome: StepResult | None = None
        self._policy_rng = Random(f"policy:{self._seed}")
        self.steps = 0
        self.total_reward = 0.0

    def advance(self, action: Action | None = None) -> bool:
        """Use a manual action or, when omitted, the next saved-policy action."""
        if self.finished:
            return False
        if action is None:
            if self._policy is None:
                raise ValueError("Manual play requires a movement action.")
            action = self._policy(self.state, self._policy_rng)

        self.outcome = self._env.step(action)
        self.state = self.outcome.state
        self.steps += 1
        self.total_reward += self.outcome.reward
        return True
