"""Reproduce this branch's sampled REINFORCE pilot comparison."""

from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean
from collections import Counter
from itertools import cycle
from math import log
from random import Random

from haunted.agents.reinforce import ReinforceAgent

from haunted.agents.reinforce import ReinforceHyperparameters
from haunted.config import load_config
from haunted.environment import HauntedHouseEnv
from haunted.evaluation import evaluate


class EntropyAgent(ReinforceAgent):
    def __init__(self, params, entropy_weight):
        super().__init__(params=params)
        self.entropy_weight = entropy_weight

    def update_episode(self, trajectory):
        # Calculate the entropy gradient at the pre-update policy.
        gradients = {}
        for state, visits in Counter(state for state, _, _ in trajectory).items():
            probabilities = self.probabilities(state)
            log_probs = {action: log(prob) for action, prob in probabilities.items() if prob > 0}
            entropy = -sum(probabilities[action] * value for action, value in log_probs.items())
            gradients[state] = {
                action: -visits * probabilities[action] * (value + entropy)
                for action, value in log_probs.items()
            }

        super().update_episode(trajectory)
        scale = self.params.learning_rate * self.entropy_weight / len(trajectory)
        for state, values in gradients.items():
            for action, value in values.items():
                self.logits[state][action] += scale * value


def train_case(config, seed, settings):
    env = HauntedHouseEnv(config)
    agent = EntropyAgent(
        ReinforceHyperparameters(learning_rate=settings["learning_rate"]),
        settings["entropy_weight"],
    )
    rng = Random(f"reinforce:{seed}")
    seeds = cycle(config.evaluation.training_seeds)
    for _ in range(settings["episodes"]):
        state = env.reset(seed=next(seeds))
        trajectory = []
        while True:
            action = agent(state, rng)
            outcome = env.step(action)
            trajectory.append((state, action, outcome.reward))
            if outcome.terminated or outcome.truncated:
                break
            state = outcome.state
        agent.update_episode(trajectory)
    return agent


CASES = (('entropy_0', {'episodes': 2000, 'learning_rate': 0.001, 'entropy_weight': 0}),
 ('entropy_0.01', {'episodes': 2000, 'learning_rate': 0.001, 'entropy_weight': 0.01}),
 ('entropy_0.1', {'episodes': 2000, 'learning_rate': 0.001, 'entropy_weight': 0.1}),
 ('entropy_1', {'episodes': 2000, 'learning_rate': 0.001, 'entropy_weight': 1}))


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
        "provenance": "Reconstructed pilot probe. The earlier audit records an entropy-only screen, but its original coefficients and raw runs are unavailable.",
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
