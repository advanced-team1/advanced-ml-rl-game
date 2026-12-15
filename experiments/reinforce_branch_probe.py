"""Reproduce this branch's sampled REINFORCE pilot comparison."""

from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean
from itertools import cycle
from random import Random

from haunted.agents.reinforce import ReinforceAgent, collect_episode

from haunted.agents.reinforce import ReinforceHyperparameters
from haunted.config import load_config
from haunted.environment import HauntedHouseEnv
from haunted.evaluation import evaluate


def train_case(config, seed, settings):
    env = HauntedHouseEnv(config)
    agent = ReinforceAgent(params=ReinforceHyperparameters(learning_rate=settings["learning_rate"]))
    rng = Random(f"reinforce:{seed}")
    seeds = cycle(config.evaluation.training_seeds)
    for _ in range(2):
        agent.state_baselines.clear()
        agent.return_baseline = 0.0
        for _ in range(settings["episodes"] // 2):
            trajectory, _, _ = collect_episode(env, agent, rng, seed=next(seeds))
            agent.update_episode(trajectory, discounted_objective=True)
    return agent


CASES = (('corrected_return', {'episodes': 4000, 'learning_rate': 0.0005}),)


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
        "source_revision": "b84852cf36653f65dba8781b36e99358c49875d7",
        "provenance": "Original audit evidence is archived alongside a reproduction checked against every saved pilot rollout.",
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
