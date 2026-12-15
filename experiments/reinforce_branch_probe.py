"""Reproduce this branch's sampled REINFORCE pilot comparison."""

from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean


from haunted.agents.reinforce import ReinforceHyperparameters, train
from haunted.config import load_config
from haunted.environment import HauntedHouseEnv
from haunted.evaluation import evaluate


def train_case(config, seed, settings):
    return train(
        HauntedHouseEnv(config),
        seed=seed, episodes=settings["episodes"],
        params=ReinforceHyperparameters(learning_rate=settings["learning_rate"]),
        training_seeds=config.evaluation.training_seeds,
    ).policy


CASES = (('episodes_2000_lr_0.001', {'episodes': 2000, 'learning_rate': 0.001}),
 ('episodes_10000_lr_0.001', {'episodes': 10000, 'learning_rate': 0.001}),
 ('episodes_2000_lr_0.01', {'episodes': 2000, 'learning_rate': 0.01}),
 ('episodes_10000_lr_0.01', {'episodes': 10000, 'learning_rate': 0.01}),
 ('episodes_2000_lr_0.1', {'episodes': 2000, 'learning_rate': 0.1}),
 ('episodes_10000_lr_0.1', {'episodes': 10000, 'learning_rate': 0.1}),
 ('episodes_2000_lr_0.5', {'episodes': 2000, 'learning_rate': 0.5}),
 ('episodes_10000_lr_0.5', {'episodes': 10000, 'learning_rate': 0.5}),
 ('episodes_2000_lr_1', {'episodes': 2000, 'learning_rate': 1.0}),
 ('episodes_10000_lr_1', {'episodes': 10000, 'learning_rate': 1.0}))


def main():
    config = load_config("configs/base.json")
    records = []
    for label, settings in CASES:
        for seed in config.evaluation.training_seeds:
            policy = train_case(config, seed, settings)
            result = evaluate(
                HauntedHouseEnv(config), policy,
                seeds=config.evaluation.pilot_seeds, max_steps=config.max_steps,
            )
            records.append({
                "case": label,
                "training_seed": seed,
                "episodes": [
                    {key: value for key, value in asdict(episode).items() if key != "elapsed_seconds"}
                    for episode in result.episodes
                ],
            })

    summary = {}
    for label, _ in CASES:
        rows = [episode for run in records if run["case"] == label for episode in run["episodes"]]
        summary[label] = {
            "escapes": sum(row["success"] for row in rows),
            "evaluation_episodes": len(rows),
            "mean_return": fmean(row["episode_return"] for row in rows),
        }

    payload = {
        "phase": "pilot",
        "source_revision": "c7307b934e054c9a9de8aba90d0c4f156fe4a2ff",
        "provenance": "Reproduction of the grid in the original experiments/reinforce_pilot_sweep.py. The uniform-policy diagnostic remains in the original script.",
        "map": {"id": config.grid.map_id, "sha256": config.grid.digest},
        "evaluation_rewards": asdict(config.rewards),
        "evaluation_max_steps": config.max_steps,
        "action_rule": "sampled softmax",
        "training_seeds": config.evaluation.training_seeds,
        "pilot_seeds": config.evaluation.pilot_seeds,
        "cases": dict(CASES),
        "summary": summary,
        "runs": records,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
