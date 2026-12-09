"""Tabular Q-Learning agent and policy for Haunted House Escape."""

from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING
import time

from ..environment import Action, Environment, State

if TYPE_CHECKING:
    from ..training import TrainingResult


@dataclass(frozen=True, slots=True)
class QLearningHyperparameters:
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_decay: float = 0.995
    min_epsilon: float = 0.01
    episodes_per_seed: int = 1000


class QLearningAgent:
    def __init__(
        self,
        actions: tuple[Action, ...] = tuple(Action),
        params: QLearningHyperparameters = QLearningHyperparameters(),
    ) -> None:
        self.actions = actions
        self.params = params
        self.epsilon = params.epsilon_start
        self.q_table: dict[State, dict[Action, float]] = {}

    def _ensure_state(self, state: State) -> dict[Action, float]:
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in self.actions}
        return self.q_table[state]

    def get_q(self, state: State, action: Action) -> float:
        return self._ensure_state(state)[action]

    def choose_action(self, state: State, rng: Random, train: bool = True) -> Action:
        """Epsilon-greedy during training; greedy tie-breaking during evaluation."""
        if train and rng.random() < self.epsilon:
            return rng.choice(self.actions)

        q_values = self._ensure_state(state)
        max_q = max(q_values.values())
        best_actions = [a for a, q in q_values.items() if q == max_q]
        return rng.choice(best_actions)

    def __call__(self, state: State, rng: Random, /) -> Action:
        """Policy protocol contract for evaluation.py and rendering.py."""
        return self.choose_action(state, rng, train=False)

    def update(
        self,
        state: State,
        action: Action,
        reward: float,
        next_state: State,
        done: bool,
    ) -> None:
        """Bellman Q-Learning update rule."""
        current_q = self.get_q(state, action)
        max_future_q = 0.0 if done else max(self._ensure_state(next_state).values())
        new_q = current_q + self.params.alpha * (
            reward + self.params.gamma * max_future_q - current_q
        )
        self.q_table[state][action] = new_q

    def decay_epsilon(self) -> None:
        self.epsilon = max(
            self.params.min_epsilon, self.epsilon * self.params.epsilon_decay
        )

    def save(self, path: str | Path) -> None:
        """Serialize Q-table to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = {
            f"{s.position[0]},{s.position[1]}|{s.collected_mask}|{s.hazard_phase}": {
                a.name: q for a, q in actions.items()
            }
            for s, actions in self.q_table.items()
        }
        target.write_text(json.dumps(serialized, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "QLearningAgent":
        """Load a saved Q-table back into a runnable Policy."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        agent = cls()
        for state_key, action_map in data.items():
            pos_str, mask_str, phase_str = state_key.split("|")
            r, c = map(int, pos_str.split(","))
            state = State(
                position=(r, c),
                collected_mask=int(mask_str),
                hazard_phase=int(phase_str),
            )
            agent.q_table[state] = {
                Action[name]: float(val) for name, val in action_map.items()
            }
        return agent


def train(
    env: Environment,
    *,
    seed: int,
    episodes: int,
    params: QLearningHyperparameters = QLearningHyperparameters(),
) -> "TrainingResult":
    """Train tabular Q-Learning and return the shared TrainingResult contract."""
    from ..training import ConvergencePoint, TrainingResult

    rng = Random(f"q_learning:{seed}")
    agent = QLearningAgent(params=params)
    convergence_points: list[ConvergencePoint] = []

    start_time = time.perf_counter()
    for episode in range(1, episodes + 1):
        state = env.reset(seed=seed + episode)
        total_reward = 0.0
        done = False

        while not done:
            action = agent.choose_action(state, rng, train=True)
            outcome = env.step(action)
            done = outcome.terminated or outcome.truncated

            agent.update(state, action, outcome.reward, outcome.state, done)
            state = outcome.state
            total_reward += outcome.reward

        agent.decay_epsilon()
        convergence_points.append(ConvergencePoint(index=episode, value=total_reward))

    elapsed = time.perf_counter() - start_time
    return TrainingResult(
        policy=agent,
        convergence_metric="episode_return",
        convergence=tuple(convergence_points),
        training_seconds=elapsed,
    )