
"""Evaluate fixed policies on explicitly supplied episode seeds."""

from collections.abc import Sequence
from dataclasses import dataclass
from random import Random
from statistics import mean
from time import perf_counter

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
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    episodes: tuple[EpisodeResult, ...]

    @property
    def mean_return(self) -> float:
        return mean(e.episode_return for e in self.episodes)

    @property
    def success_rate(self) -> float:
        return mean(e.success for e in self.episodes)

    @property
    def mean_steps(self) -> float:
        return mean(e.steps for e in self.episodes)

    @property
    def total_elapsed_seconds(self) -> float:
        return sum(e.elapsed_seconds for e in self.episodes)

    @property
    def mean_elapsed_seconds(self) -> float:
        return mean(e.elapsed_seconds for e in self.episodes)


def evaluate(
    env: Environment,
    policy: Policy,
    *,
    seeds: Sequence[int],
    max_steps: int,
) -> EvaluationResult:
    """Evaluate a fixed policy using explicit episode seeds."""

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(
            "evaluation requires a nonempty list of distinct episode seeds"
        )

    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    results = []

    for seed in seeds:
        state = env.reset(seed=seed)
        rng = Random(f"policy:{seed}")

        total = 0.0
        start_time = perf_counter()

        for step_count in range(1, max_steps + 1):
            action = policy(state, rng)
            outcome = env.step(action)

            total += outcome.reward
            state = outcome.state

            if outcome.terminated or outcome.truncated:
                elapsed = perf_counter() - start_time

                results.append(
                    EpisodeResult(
                        seed=seed,
                        episode_return=total,
                        success=outcome.success,
                        steps=step_count,
                        terminated=outcome.terminated,
                        truncated=outcome.truncated,
                        elapsed_seconds=elapsed,
                    )
                )
                break

        else:
            raise RuntimeError(
                "environment failed to signal termination or truncation "
                "at max_steps"
            )

    return EvaluationResult(tuple(results))
