"""Audit REINFORCE and compare training objectives on the original game."""

import argparse
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
from functools import cache
from itertools import cycle
import json
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from .agents.reinforce import ReinforceAgent, ReinforceHyperparameters, collect_episode
from .comparison import load_plan
from .config import ProjectConfig, load_config
from .environment import Action, HauntedHouseEnv, State
from .evaluation import evaluate

SUCCESS_SIGNAL = 100.0


@dataclass(frozen=True, slots=True)
class ExactOutcome:
    success_probability: float
    ghost_probability: float
    timeout_probability: float
    mean_return: float


def exact_outcome(
    config: ProjectConfig,
    policy: ReinforceAgent,
    *,
    state: State | None = None,
    steps_left: int | None = None,
    first_action: Action | None = None,
) -> ExactOutcome:
    """Propagate state probability through the deterministic, finite-horizon game."""
    env = HauntedHouseEnv(config)
    initial = env.reset(seed=config.evaluation.training_seeds[0]) if state is None else state
    cap = config.max_steps if steps_left is None else steps_left
    if not 0 <= cap <= config.max_steps:
        raise ValueError("steps_left must be between zero and the episode limit")

    @cache
    def distribution(current: State) -> tuple[tuple[Action, float], ...]:
        if current in policy.logits:
            return tuple(policy.probabilities(current).items())
        # An unvisited state has uniform logits. Inspect it without modifying the saved policy.
        return tuple((action, 1 / len(policy.actions)) for action in policy.actions)

    transition = cache(env.resolve_action)
    active = {initial: 1.0}
    success = ghosts = total = 0.0
    for step in range(cap):
        following = defaultdict(float)
        for current, probability in active.items():
            moves = ((first_action, 1.0),) if step == 0 and first_action is not None else distribution(current)
            for action, chance in moves:
                if chance == 0:
                    continue
                result = transition(current, action)
                mass = probability * chance
                total += mass * result.reward
                if result.success:
                    success += mass
                elif result.terminated:
                    ghosts += mass
                else:
                    following[result.state] += mass
        active = following
        if not active:
            break
    return ExactOutcome(success, ghosts, sum(active.values()), total)


def first_key(config: ProjectConfig) -> tuple[State, int] | None:
    """Find the soonest nonterminal key pickup for the after-key diagnostic."""
    env = HauntedHouseEnv(config)
    start = env.reset(seed=config.evaluation.training_seeds[0])
    seen = {start}
    pending = deque([(start, 0)])
    while pending:
        state, distance = pending.popleft()
        if distance + 1 >= config.max_steps:
            continue
        for action in Action:
            result = env.resolve_action(state, action)
            if result.terminated or result.state in seen:
                continue
            if result.state.collected_mask:
                return result.state, distance + 1
            seen.add(result.state)
            pending.append((result.state, distance + 1))
    return None


def train_stages(
    config: ProjectConfig,
    params: ReinforceHyperparameters,
    seed: int,
    stages: tuple[tuple[str, int], ...],
    *,
    discounted_objective: bool,
    episode_returns: list[float] | None = None,
) -> tuple[ReinforceAgent, list[dict]]:
    """Train every episode from the original start, with a reward signal per stage."""
    env = HauntedHouseEnv(config)
    agent = ReinforceAgent(params=params)
    rng = Random(f"reinforce:{seed}")
    environment_seeds = cycle(config.evaluation.training_seeds)
    trace = []
    for signal, episodes in stages:
        if signal not in ("return", "success") or episodes < 1:
            raise ValueError("Each stage needs a known signal and a positive episode count.")
        agent.state_baselines.clear()
        agent.return_baseline = 0.0
        wins = 0
        started = perf_counter()
        for _ in range(episodes):
            trajectory, outcome, episode_return = collect_episode(env, agent, rng, seed=next(environment_seeds))
            if episode_returns is not None:
                episode_returns.append(episode_return)
            wins += outcome.success
            if signal == "success":
                # Use a terminal success signal only in the warm-up objective.
                final_step = len(trajectory) - 1
                trajectory = [
                    (state, action, SUCCESS_SIGNAL if outcome.success and step == final_step else 0.0)
                    for step, (state, action, _) in enumerate(trajectory)
                ]
            agent.update_episode(trajectory, discounted_objective=discounted_objective)
        elapsed = perf_counter() - started
        trace.append({
            "training_signal": signal,
            "episodes": episodes,
            "training_wins": wins,
            "training_seconds": elapsed,
            "exact_outcome": asdict(exact_outcome(config, agent)),
        })
    return agent, trace


def run_pilot(
    config: ProjectConfig,
    params: ReinforceHyperparameters,
    *,
    warmup: int,
    finetune: int,
    learning_rate: float,
    baseline_path: Path,
    out: Path,
    extra_action_seeds: tuple[int, ...] = (),
) -> dict:
    if min(warmup, finetune) < 1:
        raise ValueError("warm-up and fine-tune episode counts must be positive.")
    if len(set(extra_action_seeds)) != len(extra_action_seeds) or set(extra_action_seeds) & (
        set(config.evaluation.training_seeds) | set(config.evaluation.pilot_seeds)
    ):
        raise ValueError("Extra action RNG seeds must be distinct and outside the configured train and pilot pools.")
    corrected = replace(params, learning_rate=learning_rate)
    key = first_key(config)
    saved = ReinforceAgent.load(baseline_path)
    diagnosis = {
        "uniform": asdict(exact_outcome(config, ReinforceAgent())),
        "saved_baseline": asdict(exact_outcome(config, saved)),
    }
    if key:
        state, distance = key
        diagnosis["after_key"] = {
            "state": asdict(state),
            "remaining_steps": config.max_steps - distance,
            "action_probabilities": {action.name: p for action, p in saved.probabilities(state).items()},
            "forced_action_then_saved_policy": {
                action.name: asdict(exact_outcome(
                    config, saved, state=state, steps_left=config.max_steps - distance, first_action=action,
                ))
                for action in Action
            },
        }

    variants = (
        ("legacy_return", params, False, (("return", warmup + finetune),)),
        ("corrected_return", corrected, True, (("return", warmup), ("return", finetune))),
        ("success_then_return", corrected, True, (("success", warmup), ("return", finetune))),
    )
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for name, settings, use_discount, stages in variants:
        for seed in config.evaluation.training_seeds:
            agent, trace = train_stages(config, settings, seed, stages, discounted_objective=use_discount)
            evaluation = evaluate(HauntedHouseEnv(config), agent, seeds=config.evaluation.pilot_seeds,
                                  max_steps=config.max_steps)
            policy_file = f"{name}-seed-{seed}-policy.json"
            agent.save(out / policy_file)
            runs.append({
                "variant": name, "training_seed": seed, "hyperparameters": asdict(settings),
                "discounted_start_objective": use_discount, "stages": trace,
                "pilot_episodes": [asdict(episode) for episode in evaluation.episodes],
                "policy_file": policy_file,
            })

    summary = {}
    for name, *_ in variants:
        matching = [run for run in runs if run["variant"] == name]
        sampled = [episode for run in matching for episode in run["pilot_episodes"]]
        exact = [run["stages"][-1]["exact_outcome"] for run in matching]
        summary[name] = {
            "wins": sum(episode["success"] for episode in sampled),
            "episodes": len(sampled),
            "pilot_mean_return": fmean(episode["episode_return"] for episode in sampled),
            "exact_mean_success": fmean(row["success_probability"] for row in exact),
            "exact_mean_return": fmean(row["mean_return"] for row in exact),
            "exact_min_success": min(row["success_probability"] for row in exact),
        }
    report = {
        "phase": "pilot", "map_id": config.grid.map_id, "map_digest": config.grid.digest,
        "rewards": asdict(config.rewards), "max_steps": config.max_steps,
        "training_seeds": list(config.evaluation.training_seeds),
        "pilot_seeds": list(config.evaluation.pilot_seeds),
        "episodes_per_run": warmup + finetune, "success_signal": SUCCESS_SIGNAL,
        "baseline_policy_file": str(baseline_path), "diagnosis": diagnosis,
        "summary": summary, "runs": runs,
    }
    if extra_action_seeds:
        checks = []
        for seed in extra_action_seeds:
            _, trace = train_stages(config, corrected, seed, (("success", warmup), ("return", finetune)),
                                    discounted_objective=True)
            checks.append({"action_rng_seed": seed, "exact_outcome": trace[-1]["exact_outcome"]})
        report["robustness"] = {
            "method": "success_then_return",
            "kind": "additional action RNG seeds, evaluated by exact transition probabilities",
            "minimum_success": min(check["exact_outcome"]["success_probability"] for check in checks),
            "runs": checks,
        }
    (out / "pilot_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.json"))
    parser.add_argument("--plan", type=Path, default=Path("experiments/plan.json"))
    parser.add_argument("--baseline", type=Path, default=Path("artifacts/reinforce_state_baseline_policy.json"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/reinforce_diagnosis"))
    parser.add_argument("--warmup-episodes", type=int, default=2_000)
    parser.add_argument("--finetune-episodes", type=int, default=2_000)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--extra-action-seeds", nargs="+", type=int, default=[],
                        help="retrain the candidate on extra action RNG seeds and evaluate it exactly")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        spec = load_plan(args.plan)["methods"]["reinforce"]
        report = run_pilot(config, ReinforceHyperparameters(**spec["hyperparameters"]),
                           warmup=args.warmup_episodes, finetune=args.finetune_episodes,
                           learning_rate=args.learning_rate, baseline_path=args.baseline, out=args.out,
                           extra_action_seeds=tuple(args.extra_action_seeds))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for name, result in report["summary"].items():
        print(f"{name}: {result['wins']}/{result['episodes']} pilot escapes, "
              f"mean return {result['pilot_mean_return']:.2f}, "
              f"exact mean success {result['exact_mean_success']:.2%}")
    if "robustness" in report:
        for check in report["robustness"]["runs"]:
            success = check["exact_outcome"]["success_probability"]
            print(f"Extra action RNG seed {check['action_rng_seed']}: exact success {success:.2%}")
    print(f"Pilot report and policies saved to {args.out}")


if __name__ == "__main__":
    main()
