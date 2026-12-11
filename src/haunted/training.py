"""Shared training outputs and experiment runner (Member 3)."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from random import Random
import time

from .agents import Policy, QLearningAgent
from .agents.q_learning import QLearningHyperparameters
from .config import ProjectConfig
from .environment import Environment
from .evaluation import EvaluationResult, evaluate


@dataclass(frozen=True, slots=True)
class ConvergencePoint:
    index: int
    value: float


@dataclass(frozen=True, slots=True)
class TrainingResult:
    policy: Policy
    convergence_metric: str
    convergence: tuple[ConvergencePoint, ...]
    training_seconds: float


def train_q_learning(
    env: Environment,
    config: ProjectConfig,
    params: QLearningHyperparameters = QLearningHyperparameters(),
    run_seed: int = 0,
) -> TrainingResult:
    """Train Q-Learning across training_seeds defined in ProjectConfig."""
    rng = Random(f"q_learning_train:{run_seed}")
    agent = QLearningAgent(params=params)

    convergence_points: list[ConvergencePoint] = []
    episode_index = 0
    start_time = time.perf_counter()

    for _ in range(params.episodes_per_seed):
        for env_seed in config.evaluation.training_seeds:
            episode_index += 1
            state = env.reset(seed=env_seed)
            total_reward = 0.0

            for _step in range(config.max_steps):
                action = agent.choose_action(state, rng, train=True)
                outcome = env.step(action)
                done = outcome.terminated or outcome.truncated

                agent.update(state, action, outcome.reward, outcome.state, done)
                state = outcome.state
                total_reward += outcome.reward

                if done:
                    break

            agent.decay_epsilon()
            convergence_points.append(
                ConvergencePoint(index=episode_index, value=total_reward)
            )

    elapsed = time.perf_counter() - start_time

    return TrainingResult(
        policy=agent,
        convergence_metric="episode_return",
        convergence=tuple(convergence_points),
        training_seconds=elapsed,
    )


def run_q_learning_experiment(
    env_factory: Callable[[ProjectConfig], Environment],
    config: ProjectConfig,
    artifacts_dir: str | Path = "artifacts",
    params: QLearningHyperparameters = QLearningHyperparameters(),
) -> tuple[TrainingResult, EvaluationResult]:
    """Train, evaluate on pilot seeds, and save artifacts for Phase 3 & 5."""
    env = env_factory(config)
    train_res = train_q_learning(env, config, params=params)

    pilot_eval = evaluate(
        env,
        train_res.policy,
        seeds=config.evaluation.pilot_seeds,
        max_steps=config.max_steps,
    )

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(train_res.policy, QLearningAgent):
        train_res.policy.save(out_dir / "q_learning_policy.json")

    log_payload = {
        "algorithm": "Q-Learning",
        "map_id": config.grid.map_id,
        "map_digest": config.grid.digest,
        "hyperparameters": asdict(params),
        "training_seconds": round(train_res.training_seconds, 6),
        "total_training_episodes": len(train_res.convergence),
        "pilot_mean_return": round(pilot_eval.mean_return, 4),
        "pilot_success_rate": round(pilot_eval.success_rate, 4),
        "convergence": [
            {"episode": pt.index, "return": pt.value} for pt in train_res.convergence
        ],
    }
    (out_dir / "q_learning_training.json").write_text(
        json.dumps(log_payload, indent=2), encoding="utf-8"
    )

    return train_res, pilot_eval
