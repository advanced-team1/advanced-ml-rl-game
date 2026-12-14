
"""Run a reproducible REINFORCE experiment."""

from dataclasses import asdict
import json
from pathlib import Path
from random import Random
import time

from haunted.config import load_config
from haunted.environment import HauntedHouseEnv
from haunted.evaluation import evaluate
from haunted.training import ConvergencePoint, TrainingResult
from haunted.agents.reinforce import (
    ReinforceAgent,
    ReinforceHyperparameters,
)


def main():
    # 1. Load configuration and environment.
    config = load_config("configs/base.json")
    env = HauntedHouseEnv(config)

    training_seeds = config.evaluation.training_seeds
    pilot_seeds = config.evaluation.pilot_seeds

    if not training_seeds:
        raise ValueError("Training seeds must not be empty")

    if not pilot_seeds:
        raise ValueError("Pilot seeds must not be empty")

    if set(training_seeds) & set(pilot_seeds):
        raise ValueError("Training and pilot seeds must be disjoint")

    # 2. Define hyperparameters.
    params = ReinforceHyperparameters(
        learning_rate=0.001,
        gamma=0.99,
        baseline_decay=0.9,
    )

    episodes = 2000
    rng = Random("reinforce:42")

    agent = ReinforceAgent(params=params)
    convergence = []

    # 3. Train the agent.
    start = time.perf_counter()

    for episode in range(1, episodes + 1):
        env_seed = training_seeds[
            (episode - 1) % len(training_seeds)
        ]

        state = env.reset(seed=env_seed)
        trajectory = []
        total_reward = 0.0

        for _ in range(config.max_steps):
            action = agent.choose_action(state, rng)
            outcome = env.step(action)

            trajectory.append(
                (state, action, outcome.reward)
            )

            total_reward += outcome.reward
            state = outcome.state

            if outcome.terminated or outcome.truncated:
                break

        if not trajectory:
            raise RuntimeError(
                f"Episode {episode} produced an empty trajectory"
            )

        agent.update_episode(trajectory)

        convergence.append(
            ConvergencePoint(
                index=episode,
                value=total_reward,
            )
        )

    training_seconds = time.perf_counter() - start

    train_result = TrainingResult(
        policy=agent,
        convergence_metric="episode_return",
        convergence=tuple(convergence),
        training_seconds=training_seconds,
    )

    # 4. Evaluate on pilot seeds.
    pilot = evaluate(
        env,
        train_result.policy,
        seeds=pilot_seeds,
        max_steps=config.max_steps,
    )

    # 5. Save artifacts.
    output = Path("artifacts")
    output.mkdir(parents=True, exist_ok=True)

    policy_path = output / "reinforce_state_baseline_policy.json"
    results_path = output / "reinforce_state_baseline_results.json"

    agent.save(policy_path)

    results = {
        "algorithm": "REINFORCE",
        "baseline_type": "state_dependent",
        "policy_type": "tabular_softmax",
        "gradient_scaling": "averaged_by_trajectory_length",
        "evaluation_type": "pilot",
        "map_id": config.grid.map_id,
        "map_digest": config.grid.digest,
        "hyperparameters": asdict(params),
        "episodes": episodes,
        "config_path": "configs/base.json",
        "action_rng_seed": "reinforce:42",
        "training_seed_schedule": "round_robin_by_episode",
        "max_steps": config.max_steps,
        "training_seeds": list(training_seeds),
        "pilot_seeds": list(pilot_seeds),
        "training_seconds": training_seconds,
        "pilot_mean_return": pilot.mean_return,
        "pilot_success_rate": pilot.success_rate,
        "pilot_episodes": [
            {
                "seed": item.seed,
                "return": item.episode_return,
                "success": item.success,
                "steps": item.steps,
                "elapsed_seconds": item.elapsed_seconds,
                "terminated": item.terminated,
                "truncated": item.truncated,
            }
            for item in pilot.episodes
        ],
        "convergence": [
            {
                "episode": point.index,
                "return": point.value,
            }
            for point in convergence
        ],
    }

    results_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    # 6. Display summary.
    print("\n===== REINFORCE EXPERIMENT =====")
    print(f"Training episodes: {episodes}")
    print(f"Training time: {training_seconds:.2f} seconds")
    print(f"Pilot mean return: {pilot.mean_return:.2f}")
    print(f"Pilot success rate: {pilot.success_rate:.2%}")

    for item in pilot.episodes:
        print(
            f"Seed {item.seed}: "
            f"Return={item.episode_return:.1f}, "
            f"Steps={item.steps}, "
            f"Success={item.success}, "
            f"Terminated={item.terminated}, "
            f"Truncated={item.truncated}"
        )

    print("\nSaved artifacts:")
    print(policy_path)
    print(results_path)


if __name__ == "__main__":
    main()
