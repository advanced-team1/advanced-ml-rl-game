"""Compare a reverse-start REINFORCE curriculum with a matched pilot control."""

import argparse
from collections import deque
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import fmean

from .agents.reinforce import ReinforceHyperparameters, train
from .comparison import load_plan
from .config import ProjectConfig, load_config
from .environment import Action, HauntedHouseEnv, State, StepResult
from .evaluation import evaluate


def escape_route(env: HauntedHouseEnv) -> tuple[Action, ...]:
    """Find a shortest valid route under the configured game rules and step cap."""
    initial = env.reset(seed=env.config.evaluation.training_seeds[0])
    pending = deque([(initial, ())])
    seen = {initial}
    while pending:
        state, path = pending.popleft()
        for action in Action:
            outcome = env.resolve_action(state, action)
            moves = (*path, action)
            if outcome.success:
                return moves
            if not outcome.terminated and len(moves) < env.config.max_steps and outcome.state not in seen:
                seen.add(outcome.state)
                pending.append((outcome.state, moves))
    raise ValueError("No escape route fits the configured episode limit.")


class CurriculumEnvironment:
    """Execute progressively shorter route prefixes before sampled training actions."""

    def __init__(self, env: HauntedHouseEnv, route: tuple[Action, ...], stage_episodes: int) -> None:
        if not route or stage_episodes < 1:
            raise ValueError("A route and a positive stage size are required.")
        self._env = env
        self._route = route
        self._stage_episodes = stage_episodes
        self._resets = 0

    def reset(self, *, seed: int) -> State:
        state = self._env.reset(seed=seed)
        assisted_moves = max(0, len(self._route) - 1 - self._resets // self._stage_episodes)
        self._resets += 1
        for action in self._route[:assisted_moves]:
            outcome = self._env.step(action)
            if outcome.terminated or outcome.truncated:
                raise ValueError("A curriculum prefix ended the episode.")
            state = outcome.state
        return state

    def step(self, action: Action) -> StepResult:
        return self._env.step(action)


def run_pilot(
    config: ProjectConfig,
    params: ReinforceHyperparameters,
    *,
    stage_episodes: int,
    ordinary_episodes: int,
    out: Path,
) -> dict:
    """Train both variants with equal budgets and evaluate both from the original start."""
    if min(stage_episodes, ordinary_episodes) < 1:
        raise ValueError("Stage and ordinary episode counts must be positive.")
    route = escape_route(HauntedHouseEnv(config))
    assisted_episodes = (len(route) - 1) * stage_episodes
    budget = assisted_episodes + ordinary_episodes
    pilot = config.evaluation.pilot_seeds
    training_seeds = config.evaluation.training_seeds
    out.mkdir(parents=True, exist_ok=True)
    runs = []

    for method in ("control", "curriculum"):
        for run_seed in training_seeds:
            env = HauntedHouseEnv(config)
            if method == "curriculum":
                training_env = CurriculumEnvironment(env, route, stage_episodes)
            else:
                training_env = env
            result = train(training_env, seed=run_seed, episodes=budget, params=params,
                           training_seeds=training_seeds)
            evaluation = evaluate(
                HauntedHouseEnv(config), result.policy, seeds=pilot, max_steps=config.max_steps,
            )
            policy_file = f"{method}-seed-{run_seed}-policy.json"
            result.policy.save(out / policy_file)
            runs.append({
                "method": method, "training_seed": run_seed, "policy_file": policy_file,
                "training_seconds": result.training_seconds,
                "pilot_episodes": [asdict(episode) for episode in evaluation.episodes],
            })

    summary = {}
    for method in ("control", "curriculum"):
        episodes = [episode for run in runs if run["method"] == method for episode in run["pilot_episodes"]]
        summary[method] = {
            "wins": sum(episode["success"] for episode in episodes),
            "episodes": len(episodes),
            "mean_return": fmean(episode["episode_return"] for episode in episodes),
        }
    report = {
        "phase": "pilot",
        "map_id": config.grid.map_id,
        "map_digest": config.grid.digest,
        "max_steps": config.max_steps,
        "reward_config": asdict(config.rewards),
        "training_seeds": list(training_seeds),
        "pilot_seeds": list(pilot),
        "evaluation_action_rule": "sampled",
        "hyperparameters": asdict(params),
        "shortest_escape_moves": len(route),
        "stage_episodes": stage_episodes,
        "assisted_episodes_per_curriculum_run": assisted_episodes,
        "ordinary_episodes_per_curriculum_run": ordinary_episodes,
        "total_episodes_per_run": budget,
        "summary": summary,
        "runs": runs,
    }
    (out / "pilot_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.json"))
    parser.add_argument("--plan", type=Path, default=Path("experiments/plan.json"))
    parser.add_argument("--stage-episodes", type=int, default=100)
    parser.add_argument("--ordinary-episodes", type=int, default=700)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--out", type=Path, default=Path("artifacts/reinforce_curriculum"))
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        spec = load_plan(args.plan)["methods"]["reinforce"]
        defaults = ReinforceHyperparameters(**spec["hyperparameters"])
        report = run_pilot(
            config, replace(defaults, learning_rate=args.learning_rate),
            stage_episodes=args.stage_episodes, ordinary_episodes=args.ordinary_episodes,
            out=args.out,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for method, result in report["summary"].items():
        print(f"{method}: {result['wins']}/{result['episodes']} escapes, "
              f"mean return {result['mean_return']:.2f}")
    print(f"Pilot report and policies saved to {args.out}")


if __name__ == "__main__":
    main()
