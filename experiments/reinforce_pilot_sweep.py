"""Pilot-seed diagnostic for REINFORCE (Member 5).

Trains REINFORCE at several learning rates and budgets on the three training
seeds, scores each policy on the pilot seeds only (the final seeds stay unused),
and measures how often a uniformly random policy reaches the exit.

    $env:PYTHONPATH = (Resolve-Path .\\src).Path
    & .\\.venv\\Scripts\\python.exe -B experiments\\reinforce_pilot_sweep.py
"""

from random import Random
import statistics

from haunted.agents.reinforce import ReinforceHyperparameters, train
from haunted.config import load_config
from haunted.environment import Action, HauntedHouseEnv
from haunted.evaluation import evaluate

LEARNING_RATES = (0.001, 0.01, 0.1, 0.5, 1.0)
BUDGETS = (2000, 10000)
RANDOM_EPISODES = 100_000


def random_policy_success(config, episodes: int) -> tuple[int, int]:
    env, rng, actions = HauntedHouseEnv(config), Random(0), list(Action)
    wins = 0
    for _ in range(episodes):
        env.reset(seed=1)
        for _ in range(config.max_steps):
            outcome = env.step(rng.choice(actions))
            if outcome.terminated or outcome.truncated:
                wins += outcome.success
                break
    return wins, episodes


def main() -> None:
    config = load_config("configs/base.json")
    pilot = list(config.evaluation.pilot_seeds)
    print(f"Pilot seeds {pilot} only. One policy per training seed {list(config.evaluation.training_seeds)}.")
    print(f"{'lr':>6} {'episodes':>9} | {'success per run':>17} | {'mean return per run':>26} | train s")
    for lr in LEARNING_RATES:
        for episodes in BUDGETS:
            success, returns, seconds = [], [], []
            for seed in config.evaluation.training_seeds:
                result = train(
                    HauntedHouseEnv(config), seed=seed, episodes=episodes,
                    params=ReinforceHyperparameters(learning_rate=lr),
                    training_seeds=config.evaluation.training_seeds,
                )
                scored = evaluate(HauntedHouseEnv(config), result.policy, seeds=pilot,
                                  max_steps=config.max_steps)
                success.append(round(scored.success_rate, 2))
                returns.append(round(scored.mean_return, 1))
                seconds.append(result.training_seconds)
            print(f"{lr:>6} {episodes:>9} | {str(success):>17} | {str(returns):>26} | "
                  f"{statistics.fmean(seconds):.1f}")
    wins, total = random_policy_success(config, RANDOM_EPISODES)
    print(f"\nUniform random policy: {wins} of {total} episodes reached the exit ({wins / total:.3%}).")


if __name__ == "__main__":
    main()
