
"""Tabular REINFORCE implementation for Haunted House Escape."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import count, cycle
from math import exp
from pathlib import Path
from random import Random
import json
import time

from ..environment import Action, Environment, State, StepResult
from ..training import ConvergencePoint, TrainingResult


@dataclass(frozen=True, slots=True)
class ReinforceHyperparameters:
    learning_rate: float = 0.001
    gamma: float = 0.99
    baseline_decay: float = 0.9

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")
        if not 0 <= self.baseline_decay < 1:
            raise ValueError("baseline_decay must be in [0, 1)")


class ReinforceAgent:
    """Tabular stochastic policy using softmax action probabilities."""

    def __init__(
        self,
        actions: tuple[Action, ...] = tuple(Action),
        params: ReinforceHyperparameters = ReinforceHyperparameters(),
    ) -> None:
        if not actions:
            raise ValueError("At least one action is required")

        self.actions = actions
        self.params = params

        self.logits: dict[State, dict[Action, float]] = {}
        self.return_baseline = 0.0
        self.state_baselines: dict[State, float] = {}
        self.state_visits: dict[State, int] = {}

    def _ensure_state(self, state: State) -> dict[Action, float]:
        if state not in self.logits:
            self.logits[state] = {
                action: 0.0 for action in self.actions
            }

        return self.logits[state]

    def probabilities(self, state: State) -> dict[Action, float]:
        """Return numerically stable softmax action probabilities."""

        values = self._ensure_state(state)
        maximum = max(values.values())

        exp_values = {
            action: exp(value - maximum)
            for action, value in values.items()
        }

        total = sum(exp_values.values())

        return {
            action: value / total
            for action, value in exp_values.items()
        }

    def choose_action(self, state: State, rng: Random) -> Action:
        """Sample an action from the current stochastic policy."""

        probabilities = self.probabilities(state)

        threshold = rng.random()
        cumulative = 0.0

        for action in self.actions:
            cumulative += probabilities[action]

            if threshold < cumulative:
                return action

        return self.actions[-1]

    def calculate_discounted_returns(
        self,
        rewards: list[float],
    ) -> list[float]:
        """Calculate Monte Carlo discounted returns."""

        returns = []
        discounted_return = 0.0

        for reward in reversed(rewards):
            discounted_return = (
                reward + self.params.gamma * discounted_return
            )
            returns.append(discounted_return)

        returns.reverse()
        return returns

    def __call__(self, state: State, rng: Random, /) -> Action:
        return self.choose_action(state, rng)

    def update_episode(
        self,
        trajectory: list[tuple[State, Action, float]],
        *,
        discounted_objective: bool = False,
    ) -> None:
        """Update the policy, optionally using the discounted start-state objective."""

        if not trajectory:
            raise ValueError("trajectory must not be empty")

        # 1. Calculate discounted returns.
        rewards = [reward for _, _, reward in trajectory]
        returns = self.calculate_discounted_returns(rewards)

        # 2. Track state visits.
        for state, _, _ in trajectory:
            self.state_visits[state] = (
                self.state_visits.get(state, 0) + 1
            )

        # 3. Calculate advantages using previous state baselines.
        advantages = [
            episode_return - self.state_baselines.get(state, 0.0)
            for (state, _, _), episode_return
            in zip(trajectory, returns)
        ]

        # 4. Accumulate policy gradients.
        gradients: dict[State, dict[Action, float]] = {}

        for step, ((state, selected_action, _), advantage) in enumerate(zip(trajectory, advantages)):
            if discounted_objective:
                advantage *= self.params.gamma ** step
            probabilities = self.probabilities(state)

            if state not in gradients:
                gradients[state] = {
                    action: 0.0 for action in self.actions
                }

            for action in self.actions:
                indicator = float(action == selected_action)

                gradients[state][action] += (
                    advantage
                    * (indicator - probabilities[action])
                )

        # The legacy scaling averages within an episode; the start-state objective
        # sums the score terms and gives every sampled trajectory the same weight.
        scale = self.params.learning_rate
        if not discounted_objective:
            scale /= len(trajectory)

        for state, action_gradients in gradients.items():
            for action in self.actions:
                self.logits[state][action] += (
                    scale * action_gradients[action]
                )

        # 6. Update state-dependent baselines.
        state_returns: dict[State, list[float]] = {}

        for (state, _, _), episode_return in zip(
            trajectory, returns
        ):
            state_returns.setdefault(state, []).append(episode_return)

        decay = self.params.baseline_decay

        for state, values in state_returns.items():
            observed_mean = sum(values) / len(values)
            old_baseline = self.state_baselines.get(state, 0.0)

            self.state_baselines[state] = (
                decay * old_baseline
                + (1.0 - decay) * observed_mean
            )

        # 7. Update global baseline for monitoring.
        episode_mean_return = sum(returns) / len(returns)

        self.return_baseline = (
            decay * self.return_baseline
            + (1.0 - decay) * episode_mean_return
        )

    def save(self, path: str | Path) -> None:
        """Save policy parameters, baselines, and visit counts."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        serialized = {
            (
                f"{state.position[0]},{state.position[1]}|"
                f"{state.collected_mask}|{state.hazard_phase}"
            ): {
                action.name: value
                for action, value in action_logits.items()
            }
            for state, action_logits in self.logits.items()
        }

        serialized_baselines = {
            (
                f"{state.position[0]},{state.position[1]}|"
                f"{state.collected_mask}|{state.hazard_phase}"
            ): value
            for state, value in self.state_baselines.items()
        }

        serialized_visits = {
            (
                f"{state.position[0]},{state.position[1]}|"
                f"{state.collected_mask}|{state.hazard_phase}"
            ): count
            for state, count in self.state_visits.items()
        }

        data = {
            "logits": serialized,
            "return_baseline": self.return_baseline,
            "state_baselines": serialized_baselines,
            "state_visits": serialized_visits,
            "hyperparameters": {
                "learning_rate": self.params.learning_rate,
                "gamma": self.params.gamma,
                "baseline_decay": self.params.baseline_decay,
            },
        }

        target.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ReinforceAgent":
        """Load a saved tabular REINFORCE policy."""

        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))

        params = ReinforceHyperparameters(
            **data["hyperparameters"]
        )

        agent = cls(params=params)

        def parse_state(state_key: str) -> State:
            position_part, collected_mask, hazard_phase = (
                state_key.split("|")
            )

            x, y = map(int, position_part.split(","))

            return State(
                position=(x, y),
                collected_mask=int(collected_mask),
                hazard_phase=int(hazard_phase),
            )

        # Restore policy logits.
        for state_key, action_values in data["logits"].items():
            state = parse_state(state_key)

            agent.logits[state] = {
                action: float(action_values[action.name])
                for action in agent.actions
            }

        # Restore state-dependent baselines.
        agent.state_baselines = {
            parse_state(state_key): float(value)
            for state_key, value
            in data["state_baselines"].items()
        }

        # Restore state visit counts.
        agent.state_visits = {
            parse_state(state_key): int(count)
            for state_key, count
            in data["state_visits"].items()
        }

        agent.return_baseline = float(
            data["return_baseline"]
        )

        return agent


def collect_episode(
    env: Environment, agent: ReinforceAgent, rng: Random, *, seed: int,
) -> tuple[list[tuple[State, Action, float]], StepResult, float]:
    """Sample an episode through the environment's standard reset and step API."""
    state = env.reset(seed=seed)
    trajectory = []
    total_reward = 0.0
    while True:
        action = agent.choose_action(state, rng)
        outcome = env.step(action)
        trajectory.append((state, action, outcome.reward))
        total_reward += outcome.reward
        if outcome.terminated or outcome.truncated:
            return trajectory, outcome, total_reward
        state = outcome.state


def train(
    env: Environment,
    *,
    seed: int,
    episodes: int,
    params: ReinforceHyperparameters = ReinforceHyperparameters(),
    training_seeds: Sequence[int] | None = None,
) -> TrainingResult:
    """Train and record episode returns using the supplied environment seed stream."""

    if episodes < 1:
        raise ValueError("episodes must be positive")
    if training_seeds is not None and not training_seeds:
        raise ValueError("training_seeds must not be empty")

    env_seeds = count(seed + 1) if training_seeds is None else cycle(training_seeds)
    rng = Random(f"reinforce:{seed}")
    agent = ReinforceAgent(params=params)

    convergence_points = []
    start_time = time.perf_counter()

    for episode in range(1, episodes + 1):
        trajectory, _, total_reward = collect_episode(env, agent, rng, seed=next(env_seeds))

        agent.update_episode(trajectory)

        convergence_points.append(
            ConvergencePoint(
                index=episode,
                value=total_reward,
            )
        )

    elapsed = time.perf_counter() - start_time

    return TrainingResult(
        policy=agent,
        convergence_metric="episode_return",
        convergence=tuple(convergence_points),
        training_seconds=elapsed,
    )
