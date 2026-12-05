"""Evaluate fixed policies on explicitly supplied episode seeds."""

from collections.abc import Sequence
from dataclasses import dataclass
from random import Random
from statistics import mean

from .agents import Policy
from .environment import Environment


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    seed: int
    episode_return: float
    success: bool
    steps: int
    terminated: bool
    truncated: bool


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    episodes: tuple[EpisodeResult, ...]

    @property
    def mean_return(self) -> float:
        return mean(episode.episode_return for episode in self.episodes)

    @property
    def success_rate(self) -> float:
        return mean(episode.success for episode in self.episodes)


def evaluate(
    env: Environment, policy: Policy, *, seeds: Sequence[int], max_steps: int
) -> EvaluationResult:
    """Sum undiscounted rewards per episode using separate environment and policy RNGs."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("evaluation requires a nonempty list of distinct episode seeds")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    results = []
    for seed in seeds:
        state = env.reset(seed=seed)
        rng = Random(f"policy:{seed}")
        total = 0.0
        for step_count in range(1, max_steps + 1):
            outcome = env.step(policy(state, rng))
            total += outcome.reward
            state = outcome.state
            if outcome.terminated or outcome.truncated:
                results.append(
                    EpisodeResult(
                        seed, total, outcome.success, step_count,
                        outcome.terminated, outcome.truncated,
                    )
                )
                break
        else:
            raise RuntimeError("environment failed to signal termination or truncation at max_steps")
    return EvaluationResult(tuple(results))
