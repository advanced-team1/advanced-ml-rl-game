"""Phase 3 comparison harness (Member 5).

Stages, run in this order (all from the repository root with PYTHONPATH=src):

    python -m haunted.comparison train    --phase pilot       # train repeats, write the freeze record
    python -m haunted.comparison evaluate --phase pilot       # verify the freeze, play the episodes
    python -m haunted.comparison report   --phase pilot       # tables and plots from the run records

    python -m haunted.comparison seeds                        # release the final seed list (once)
    python -m haunted.comparison train    --phase final
    python -m haunted.comparison evaluate --phase final --seeds experiments/final_seeds.json
    python -m haunted.comparison report   --phase final

Training writes every policy and a freeze record with file digests. Evaluation
refuses to run if the config, plan or any policy changed after that record was
written, so every method is scored on the same episodes under the same frozen
setup. See experiments/README.md for the record format.
"""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
import subprocess

from . import plots
from .agents.q_learning import QLearningAgent, QLearningHyperparameters
from .agents.reinforce import ReinforceAgent, ReinforceHyperparameters
from .agents.reinforce import train as train_reinforce
from .agents.value_iteration import load_policy, save_result, value_iteration
from .config import ProjectConfig, load_config
from .environment import Action, HauntedHouseEnv, State
from .evaluation import evaluate
from .training import train_q_learning

SCHEMA_VERSION = 1
PHASES = ("pilot", "final")
METHODS = ("value_iteration", "q_learning", "reinforce")
LABELS = {"value_iteration": "Value Iteration", "q_learning": "Q-learning", "reinforce": "REINFORCE"}
COLORS = {"value_iteration": "#0072B2", "q_learning": "#E69F00", "reinforce": "#009E73"}
FIRST_FINAL_SEED = 301
SMOOTHING_WINDOW = 50

DEFAULT_PLAN = {
    "schema_version": SCHEMA_VERSION,
    "methods": {
        "value_iteration": {
            "solves": 3,
            "hyperparameters": {"gamma": 0.99, "theta": 1e-8},
        },
        "q_learning": {
            "hyperparameters": {
                "alpha": 0.1, "gamma": 0.99, "epsilon_start": 1.0,
                "epsilon_decay": 0.995, "min_epsilon": 0.01, "episodes_per_seed": 1000,
            },
        },
        "reinforce": {
            "episodes": 2000,
            "evaluation_action_rule": "sampled",
            "hyperparameters": {"learning_rate": 0.001, "gamma": 0.99, "baseline_decay": 0.9},
        },
    },
}

ACTION_RULES = {
    "value_iteration": "greedy table lookup; ties to the first action in UP, RIGHT, DOWN, LEFT order",
    "q_learning": "greedy over the Q-table; ties broken with the policy RNG",
    "reinforce:sampled": "sampled from the softmax action probabilities",
    "reinforce:greedy": "highest softmax probability; ties to the first action",
}
TIMER_BOUNDARY = {
    "value_iteration": (
        "training_seconds is the Bellman sweeps only. model_build_seconds is planner and "
        "transition-table construction. Both come from value_iteration()."
    ),
    "q_learning": "training_seconds is the episode loop in train_q_learning() (env stepping included).",
    "reinforce": "training_seconds is the episode loop in reinforce.train() (env stepping included).",
}


class FreezeError(RuntimeError):
    """Something changed after the freeze record was written."""


# --------------------------------------------------------------------------- helpers


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_digest(value: object) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git_info(root: Path) -> dict:
    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, timeout=15
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": run("rev-parse", "HEAD") or "unknown",
        "tracked_files_modified": None if status is None else bool(status),
    }


def machine_info() -> dict:
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python_implementation": platform.python_implementation(),
        "timer": "time.perf_counter, one process, no other timing runs in parallel",
    }


def config_snapshot(config: ProjectConfig, config_path: Path) -> dict:
    return {
        "path": Path(config_path).as_posix(),
        "sha256": sha256_file(config_path),
        "map_id": config.grid.map_id,
        "map_sha256": config.grid.digest,
        "rewards": asdict(config.rewards),
        "max_steps": config.max_steps,
        "training_seeds": list(config.evaluation.training_seeds),
        "pilot_seeds": list(config.evaluation.pilot_seeds),
        "final_episode_count": config.evaluation.final_episode_count,
    }


# --------------------------------------------------------------------------- final seeds


def generate_final_seeds(config: ProjectConfig, start: int = FIRST_FINAL_SEED) -> list[int]:
    """The next unused integers from `start`, skipping training and pilot seeds."""
    taken = set(config.evaluation.training_seeds) | set(config.evaluation.pilot_seeds)
    seeds, candidate = [], start
    while len(seeds) < config.evaluation.final_episode_count:
        if candidate not in taken:
            seeds.append(candidate)
        candidate += 1
    return seeds


def validate_final_seeds(seeds: object, config: ProjectConfig) -> tuple[int, ...]:
    """Check the count, uniqueness and disjointness the protocol requires."""
    if not isinstance(seeds, (list, tuple)) or any(type(s) is not int for s in seeds):
        raise ValueError("final seeds must be a list of integers")
    if len(seeds) != config.evaluation.final_episode_count:
        raise ValueError(
            f"expected {config.evaluation.final_episode_count} final seeds, got {len(seeds)}"
        )
    if len(set(seeds)) != len(seeds):
        raise ValueError("final seeds must be distinct")
    overlap = set(seeds) & (set(config.evaluation.training_seeds) | set(config.evaluation.pilot_seeds))
    if overlap:
        raise ValueError(f"final seeds overlap training or pilot seeds: {sorted(overlap)}")
    return tuple(seeds)


def write_final_seeds(path: Path, seeds: list[int], config: ProjectConfig) -> dict:
    validate_final_seeds(seeds, config)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "released_utc": _now(),
        "count": len(seeds),
        "seeds": list(seeds),
        "seeds_sha256": canonical_digest(list(seeds)),
        "disjoint_from": {
            "training_seeds": list(config.evaluation.training_seeds),
            "pilot_seeds": list(config.evaluation.pilot_seeds),
        },
        "map_sha256": config.grid.digest,
    }
    _write_json(Path(path), payload)
    return payload


def load_final_seeds(path: Path, config: ProjectConfig) -> tuple[tuple[int, ...], str]:
    data = _read_json(path)
    seeds = validate_final_seeds(data.get("seeds"), config)
    digest = canonical_digest(list(seeds))
    if digest != data.get("seeds_sha256"):
        raise ValueError(f"{path}: seed list was edited after release")
    return seeds, digest


# --------------------------------------------------------------------------- plan


def load_plan(path: Path | None) -> dict:
    plan = json.loads(json.dumps(DEFAULT_PLAN)) if path is None else _read_json(path)
    methods = plan.get("methods", {})
    if set(methods) != set(METHODS):
        raise ValueError(f"plan.methods must contain exactly: {', '.join(METHODS)}")
    try:
        QLearningHyperparameters(**methods["q_learning"]["hyperparameters"])
        ReinforceHyperparameters(**methods["reinforce"]["hyperparameters"])
    except TypeError as error:
        raise ValueError(f"plan hyperparameters: {error}") from error
    if methods["reinforce"].get("evaluation_action_rule", "sampled") not in ("sampled", "greedy"):
        raise ValueError("reinforce evaluation_action_rule must be 'sampled' or 'greedy'")
    if type(methods["reinforce"]["episodes"]) is not int or methods["reinforce"]["episodes"] < 1:
        raise ValueError("reinforce episodes must be a positive integer")
    reinforce = methods["reinforce"]
    if "success_warmup_episodes" in reinforce:
        warmup = reinforce["success_warmup_episodes"]
        if type(warmup) is not int or not 0 < warmup < reinforce["episodes"]:
            raise ValueError("reinforce success_warmup_episodes must be a positive integer below episodes")
    if type(methods["value_iteration"]["solves"]) is not int or methods["value_iteration"]["solves"] < 1:
        raise ValueError("value_iteration solves must be a positive integer")
    return plan


def action_rule(method: str, plan: dict) -> str:
    if method == "reinforce":
        return ACTION_RULES[f"reinforce:{plan['methods']['reinforce'].get('evaluation_action_rule', 'sampled')}"]
    return ACTION_RULES[method]


# --------------------------------------------------------------------------- policies


class TablePolicy:
    """Plays a Value Iteration action table through the shared policy interface."""

    def __init__(self, table: dict[State, Action]) -> None:
        self.table = table

    def __call__(self, state: State, rng, /) -> Action:
        return self.table[state]


class GreedyReinforce:
    """Plays the most likely REINFORCE action instead of sampling."""

    def __init__(self, agent: ReinforceAgent) -> None:
        self.agent = agent

    def __call__(self, state: State, rng, /) -> Action:
        probabilities = self.agent.probabilities(state)
        best = max(probabilities.values())
        return next(a for a in self.agent.actions if probabilities[a] == best)


def load_frozen_policy(method: str, path: Path, plan: dict):
    if method == "value_iteration":
        return TablePolicy(load_policy(path))
    if method == "q_learning":
        return QLearningAgent.load(path)
    agent = ReinforceAgent.load(path)
    rule = plan["methods"]["reinforce"].get("evaluation_action_rule", "sampled")
    return agent if rule == "sampled" else GreedyReinforce(agent)


# --------------------------------------------------------------------------- training stage


def _convergence(metric: str, values: list[float]) -> dict:
    return {"metric": metric, "points": [{"index": i, "value": v} for i, v in enumerate(values, 1)]}


def _train_one(method: str, config: ProjectConfig, plan: dict, run_dir: Path, seed: int | None) -> dict:
    spec = plan["methods"][method]
    policy_file = run_dir / "policy.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    if method == "value_iteration":
        result = value_iteration(config, **spec["hyperparameters"])
        save_result(result, config, run_dir)
        return {
            "convergence": _convergence("bellman_residual_by_sweep", list(result.residuals)),
            "training_seconds": result.solve_seconds,
            "model_build_seconds": result.model_seconds,
            "training_budget": {"solves_in_series": spec["solves"], "sweeps": result.sweeps,
                                "states": result.num_states},
            "policy_file": policy_file,
        }
    if method == "reinforce" and "success_warmup_episodes" in spec:
        from .reinforce_diagnosis import train_stages

        warmup = spec["success_warmup_episodes"]
        finetune = spec["episodes"] - warmup
        episode_returns = []
        policy, stages = train_stages(
            config, ReinforceHyperparameters(**spec["hyperparameters"]), seed,
            (("success", warmup), ("return", finetune)),
            discounted_objective=True, episode_returns=episode_returns,
        )
        policy.save(policy_file)
        return {
            "convergence": _convergence("episode_return", episode_returns),
            "training_seconds": sum(stage["training_seconds"] for stage in stages),
            "model_build_seconds": None,
            "training_budget": {"episodes": spec["episodes"], "success_warmup_episodes": warmup},
            "training_stages": stages,
            "timer_boundary": (
                "training_seconds sums the two episode loops, including env stepping. "
                "The between-stage exact outcome checks are excluded."
            ),
            "policy_file": policy_file,
        }
    env = HauntedHouseEnv(config)
    if method == "q_learning":
        params = QLearningHyperparameters(**spec["hyperparameters"])
        trained = train_q_learning(env, config, params=params, run_seed=seed)
        budget = {"episodes": len(trained.convergence)}
    else:
        params = ReinforceHyperparameters(**spec["hyperparameters"])
        trained = train_reinforce(
            env, seed=seed, episodes=spec["episodes"], params=params,
            training_seeds=config.evaluation.training_seeds,
        )
        budget = {"episodes": spec["episodes"]}
    trained.policy.save(policy_file)
    return {
        "convergence": _convergence(trained.convergence_metric, [p.value for p in trained.convergence]),
        "training_seconds": trained.training_seconds,
        "model_build_seconds": None,
        "training_budget": budget,
        "policy_file": policy_file,
    }


def train_stage(config: ProjectConfig, config_path: Path, plan: dict, phase: str,
                runs_root: Path, *, force: bool = False) -> dict:
    freeze_path = runs_root / f"{phase}-freeze.json"
    if freeze_path.exists() and not force:
        raise FreezeError(f"{freeze_path} already exists. Use --force to retrain and refreeze.")
    root = Path(config_path).resolve().parent.parent
    git = git_info(root)
    machine = machine_info()
    training_seeds = list(config.evaluation.training_seeds)
    repeat_count = len(training_seeds)
    runs = []
    for method in METHODS:
        count = plan["methods"][method]["solves"] if method == "value_iteration" else repeat_count
        for index in range(1, count + 1):
            seed = None if method == "value_iteration" else training_seeds[index - 1]
            run_id = f"{phase}-{method}-r{index}"
            run_dir = runs_root / run_id
            outcome = _train_one(method, config, plan, run_dir, seed)
            policy_file = outcome.pop("policy_file")
            spec = plan["methods"][method]
            record = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "algorithm": method,
                "phase": phase,
                "status": "trained",
                "git_commit": git["commit"],
                "tracked_files_modified": git["tracked_files_modified"],
                "python_version": platform.python_version(),
                "machine": machine,
                "map": {"id": config.grid.map_id, "sha256": config.grid.digest},
                "config": config_snapshot(config, config_path),
                "hyperparameters": {
                    **spec["hyperparameters"],
                    **{key: spec[key] for key in ("episodes", "success_warmup_episodes") if key in spec},
                    "evaluation_action_rule": action_rule(method, plan),
                },
                "repeat_index": index,
                "repeat_count": count,
                "training_seed": seed,
                "deterministic": method == "value_iteration",
                "timer_boundary": TIMER_BOUNDARY[method],
                "evaluation_seeds": None,
                "evaluation_episodes": 0,
                "mean_return": None,
                "success_rate": None,
                "episode_records": [],
                **outcome,
                "policy": {"file": "policy.json", "sha256": sha256_file(policy_file)},
            }
            _write_json(run_dir / "record.json", record)
            runs.append({"run_id": run_id, "algorithm": method, "policy_sha256": record["policy"]["sha256"]})
            print(f"trained {run_id}: {record['training_seconds']:.4f}s")
    freeze = {
        "schema_version": SCHEMA_VERSION,
        "phase": phase,
        "frozen_utc": _now(),
        "git_commit": git["commit"],
        "tracked_files_modified": git["tracked_files_modified"],
        "config_sha256": sha256_file(config_path),
        "map_sha256": config.grid.digest,
        "plan_sha256": canonical_digest(plan),
        "plan": plan,
        "evaluation_action_rules": {m: action_rule(m, plan) for m in METHODS},
        "max_steps": config.max_steps,
        "runs": runs,
    }
    _write_json(freeze_path, freeze)
    print(f"wrote {freeze_path}")
    return freeze


# --------------------------------------------------------------------------- evaluation stage


def verify_freeze(config: ProjectConfig, config_path: Path, plan: dict, phase: str,
                  runs_root: Path) -> dict:
    freeze_path = runs_root / f"{phase}-freeze.json"
    if not freeze_path.exists():
        raise FreezeError(f"{freeze_path} not found. Run the train stage first.")
    freeze = _read_json(freeze_path)
    problems = []
    if sha256_file(config_path) != freeze["config_sha256"]:
        problems.append("config file changed after the freeze")
    if config.grid.digest != freeze["map_sha256"]:
        problems.append("map changed after the freeze")
    if canonical_digest(plan) != freeze["plan_sha256"]:
        problems.append("plan (hyperparameters or action rules) changed after the freeze")
    for run in freeze["runs"]:
        policy = runs_root / run["run_id"] / "policy.json"
        if not policy.exists() or sha256_file(policy) != run["policy_sha256"]:
            problems.append(f"policy for {run['run_id']} changed or is missing")
    if problems:
        raise FreezeError("; ".join(problems))
    current = git_info(Path(config_path).resolve().parent.parent)["commit"]
    if "unknown" not in (current, freeze["git_commit"]) and current != freeze["git_commit"]:
        print(f"warning: HEAD is {current[:8]} but the freeze was written at {freeze['git_commit'][:8]}")
    return freeze


def evaluation_seeds(phase: str, config: ProjectConfig, seeds_path: Path | None):
    if phase == "pilot":
        return tuple(config.evaluation.pilot_seeds), None
    if seeds_path is None:
        raise ValueError("final evaluation needs --seeds experiments/final_seeds.json")
    seeds, digest = load_final_seeds(seeds_path, config)
    return seeds, {"file": Path(seeds_path).as_posix(), "seeds_sha256": digest}


def evaluate_stage(config: ProjectConfig, config_path: Path, plan: dict, phase: str,
                   runs_root: Path, seeds_path: Path | None = None) -> list[dict]:
    freeze = verify_freeze(config, config_path, plan, phase, runs_root)
    seeds, seed_ref = evaluation_seeds(phase, config, seeds_path)
    updated = []
    for run in freeze["runs"]:
        record_path = runs_root / run["run_id"] / "record.json"
        record = _read_json(record_path)
        policy = load_frozen_policy(run["algorithm"], runs_root / run["run_id"] / "policy.json", plan)
        result = evaluate(HauntedHouseEnv(config), policy, seeds=list(seeds), max_steps=config.max_steps)
        rows = [
            {"seed": e.seed, "return": e.episode_return, "success": e.success, "steps": e.steps,
             "terminated": e.terminated, "truncated": e.truncated}
            for e in result.episodes
        ]
        record.update(
            status="evaluated",
            evaluation_seeds=list(seeds),
            evaluation_episodes=len(rows),
            mean_return=result.mean_return,
            success_rate=result.success_rate,
            episode_records=rows,
            identical_episodes=len({(r["return"], r["steps"], r["success"]) for r in rows}) == 1,
            freeze={"file": f"{phase}-freeze.json", "frozen_utc": freeze["frozen_utc"],
                    "final_seed_list": seed_ref},
        )
        _write_json(record_path, record)
        updated.append(record)
        print(f"evaluated {run['run_id']}: return {result.mean_return:.2f}, success {result.success_rate:.2f}")
    return updated


# --------------------------------------------------------------------------- summary


def metric_stats(values) -> dict:
    values = list(values)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
    }


def _ending(row: dict) -> str:
    if row["success"]:
        return "success"
    return "ghost" if row["terminated"] else "timeout"


def summarize(records: list[dict]) -> dict:
    """Aggregate per-run records into per-method statistics (sample SD across runs)."""
    if not records or any(r["status"] != "evaluated" for r in records):
        raise ValueError("every run must be evaluated before summarizing")
    phases = {r["phase"] for r in records}
    if len(phases) != 1:
        raise ValueError("records come from more than one phase")
    methods = {}
    for method in METHODS:
        runs = sorted((r for r in records if r["algorithm"] == method), key=lambda r: r["repeat_index"])
        if not runs:
            continue
        per_episodes = {r["evaluation_episodes"] for r in runs}
        if len(per_episodes) != 1:
            raise ValueError(f"{method}: runs used different episode counts")
        endings = {"success": 0, "ghost": 0, "timeout": 0}
        for run in runs:
            for row in run["episode_records"]:
                endings[_ending(row)] += 1
        build = [r["model_build_seconds"] for r in runs if r["model_build_seconds"] is not None]
        methods[method] = {
            "label": LABELS[method],
            "run_ids": [r["run_id"] for r in runs],
            "training_seeds": [r["training_seed"] for r in runs],
            "run_count": len(runs),
            "episodes_per_run": per_episodes.pop(),
            "total_episodes": sum(r["evaluation_episodes"] for r in runs),
            "distinct_policies": len({r["policy"]["sha256"] for r in runs}),
            "deterministic": runs[0]["deterministic"],
            "all_runs_identical_episodes": all(r["identical_episodes"] for r in runs),
            "evaluation_action_rule": runs[0]["hyperparameters"]["evaluation_action_rule"],
            "training_budget": runs[0]["training_budget"],
            "timer_boundary": runs[0]["timer_boundary"],
            "mean_return": metric_stats(r["mean_return"] for r in runs),
            "success_rate": metric_stats(r["success_rate"] for r in runs),
            "mean_steps": metric_stats(
                statistics.fmean(row["steps"] for row in r["episode_records"]) for r in runs
            ),
            "training_seconds": metric_stats(r["training_seconds"] for r in runs),
            "model_build_seconds": metric_stats(build) if build else None,
            "end_to_end_seconds": metric_stats(
                r["training_seconds"] + (r["model_build_seconds"] or 0.0) for r in runs
            ),
            "episode_endings": endings,
            "plot_inputs": {
                r["run_id"]: {"metric": r["convergence"]["metric"],
                              "values": [p["value"] for p in r["convergence"]["points"]]}
                for r in runs
            },
        }
    first = records[0]
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": phases.pop(),
        "git_commit": first["git_commit"],
        "machine": first["machine"],
        "map": first["map"],
        "evaluation_seeds": first["evaluation_seeds"],
        "freeze": first["freeze"],
        "variability_statistic": "sample standard deviation (n-1) of the per-run metric across runs",
        "methods": methods,
    }


# --------------------------------------------------------------------------- tables


def _pm(stat: dict | None, digits: int = 2, scale: float = 1.0, unit: str = "") -> str:
    if stat is None:
        return "n/a"
    mean = f"{stat['mean'] * scale:.{digits}f}{unit}"
    if stat["sd"] is None:
        return mean
    return f"{mean} ± {stat['sd'] * scale:.{digits}f}{unit}"


def _range(stat: dict, digits: int = 2, scale: float = 1.0, unit: str = "") -> str:
    return f"{stat['min'] * scale:.{digits}f}{unit} to {stat['max'] * scale:.{digits}f}{unit}"


def _budget(budget: dict) -> str:
    if "sweeps" in budget:
        return f"{budget['solves_in_series']} solves, {budget['states']} states, {budget['sweeps']} sweeps"
    episodes = budget["episodes"]
    if "success_warmup_episodes" in budget:
        warmup = budget["success_warmup_episodes"]
        return f"{episodes} episodes per run ({warmup} success-only, {episodes - warmup} original rewards)"
    return f"{episodes} training episodes per run"


def table_rows(summary: dict) -> list[dict]:
    rows = []
    for method, m in summary["methods"].items():
        build = m["model_build_seconds"]
        rows.append({
            "method": m["label"],
            "runs": m["run_count"],
            "episodes_per_run": m["episodes_per_run"],
            "mean_return": _pm(m["mean_return"]),
            "return_range": _range(m["mean_return"]),
            "success_rate": _pm(m["success_rate"], 1, 100, "%"),
            "mean_steps": _pm(m["mean_steps"], 1),
            "training_seconds": _pm(m["training_seconds"], 4),
            "model_build_seconds": _pm(build, 4),
            "end_to_end_seconds": _pm(m["end_to_end_seconds"], 4),
            "training_budget": _budget(m["training_budget"]),
            "distinct_policies": m["distinct_policies"],
            "evaluation_action_rule": m["evaluation_action_rule"],
            "ghost_endings": m["episode_endings"]["ghost"],
            "timeouts": m["episode_endings"]["timeout"],
            "run_ids": ", ".join(m["run_ids"]),
        })
    return rows


def _md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def metric_leaders(summary: dict) -> list[str]:
    """Describe the best observed means, preserving ties."""
    methods = list(summary["methods"].values())
    metrics = (
        ("Mean return", "mean_return", max, ".2f"),
        ("Success rate", "success_rate", max, ".1%"),
        ("End-to-end training cost", "end_to_end_seconds", min, ".4f"),
    )
    lines = []
    for label, key, best_of, format_spec in metrics:
        best = best_of(method[key]["mean"] for method in methods)
        leaders = [method["label"] for method in methods if method[key]["mean"] == best]
        unit = " s" if key == "end_to_end_seconds" else ""
        lines.append(f"- **{label}** — {', '.join(leaders)} ({best:{format_spec}}{unit}).")
    return lines


def results_markdown(summary: dict) -> str:
    phase, rows = summary["phase"], table_rows(summary)
    seeds = summary["evaluation_seeds"]
    banner = (
        "> **Pilot rehearsal.** These numbers check the pipeline and support tuning. "
        "They are not the final comparison.\n\n" if phase == "pilot" else ""
    )
    out = [
        f"# Comparison results ({phase})",
        "",
        banner + f"Code revision `{summary['git_commit'][:12]}`, map `{summary['map']['id']}` "
        f"(SHA-256 `{summary['map']['sha256'][:12]}`), {len(seeds)} evaluation episodes per run on seeds "
        f"{seeds[0]} to {seeds[-1]}"
        + (f" (final list digest `{summary['freeze']['final_seed_list']['seeds_sha256'][:12]}`)."
           if summary["freeze"].get("final_seed_list") else " (the configured pilot seeds)."),
        f"Machine: {summary['machine']['platform']}; {summary['machine']['processor']}.",
        "",
        "## Table 1. Return and success on shared evaluation episodes",
        "",
        _md_table(
            ["Method", "Runs", "Episodes per run", "Mean return (mean ± SD across runs)",
             "Run range", "Success rate (mean ± SD)", "Mean steps", "Record IDs"],
            [[r["method"], r["runs"], r["episodes_per_run"], r["mean_return"], r["return_range"],
              r["success_rate"], r["mean_steps"], r["run_ids"]] for r in rows],
        ),
        "",
        "SD is the sample standard deviation of the per-run metric across independent runs. "
        "Mean return is the undiscounted reward sum per episode.",
        "",
        "## Table 2. Training cost",
        "",
        _md_table(
            ["Method", "Budget", "Training or solve seconds", "Model build seconds",
             "End-to-end seconds"],
            [[r["method"], r["training_budget"], r["training_seconds"], r["model_build_seconds"],
              r["end_to_end_seconds"]] for r in rows],
        ),
        "",
        "Timer boundaries: " + " ".join(
            f"{m['label']}: {m['timer_boundary']}" for m in summary["methods"].values()
        ),
        "",
        "## Table 3. How episodes ended and how actions were chosen",
        "",
        _md_table(
            ["Method", "Distinct policies", "Ghost endings", "Timeouts", "Evaluation action rule"],
            [[r["method"], f"{r['distinct_policies']} of {r['runs']}", r["ghost_endings"],
              r["timeouts"], r["evaluation_action_rule"]] for r in rows],
        ),
        "",
        "## Leaders by metric",
        "",
        *metric_leaders(summary),
        "",
        "End-to-end time includes Value Iteration model construction. The methods use different "
        "training budgets, so these timings describe this experiment.",
        "",
        "## Reading the variability",
        "",
    ]
    for method, m in summary["methods"].items():
        if m["deterministic"] and m["distinct_policies"] == 1:
            out.append(
                f"- {m['label']} is deterministic: {m['run_count']} solves produced one identical policy, "
                "so return and success do not vary across runs and the repeats only supply timing "
                "variability."
            )
        elif m["deterministic"]:
            out.append(
                f"- {m['label']} should be deterministic but {m['run_count']} solves produced "
                f"{m['distinct_policies']} different policies. Check the solver before trusting this table."
            )
        elif m["all_runs_identical_episodes"]:
            out.append(
                f"- {m['label']}: every evaluation episode in every run was identical, so the evaluation "
                "seeds add no variation. Variability comes from the independent training runs."
            )
    reinforce = summary["methods"].get("reinforce")
    if reinforce and "success_warmup_episodes" in reinforce["training_budget"]:
        out += [
            "",
            "REINFORCE used a terminal success-only training signal during warm-up "
            "and the original game rewards during fine-tuning. The convergence plot "
            "uses the original game returns throughout. All evaluations use the original rewards.",
        ]
    out += [
        "",
        "## Figures",
        "",
        "- `returns.svg`: mean return per method, whiskers show SD across runs, dots show single runs.",
        "- `success_rate.svg`: success rate per method with the same whiskers and dots.",
        "- `training_time.svg`: training or solve time and Value Iteration model build time (log scale).",
        "- `convergence_value_iteration.svg`: Bellman residual by sweep (x axis is sweeps).",
        f"- `convergence_q_learning.svg`, `convergence_reinforce.svg`: training episode return, "
        f"{SMOOTHING_WINDOW}-episode moving average (x axis is training episodes).",
        "",
    ]
    return "\n".join(out)


def write_csv(summary: dict, path: Path) -> None:
    rows = table_rows(summary)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- figures


def moving_average(values: list[float], window: int) -> list[float]:
    out, total = [], 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def _bar(method, stat, label=None, color=None, points=None):
    return {"label": label or LABELS[method], "value": stat["mean"], "error": stat["sd"],
            "points": points or [], "color": color or COLORS[method]}


def make_figures(summary: dict, records: list[dict]) -> dict[str, str]:
    methods = summary["methods"]
    by_run = {r["run_id"]: r for r in records}
    runs_note = "Bars: mean over independent runs. Whiskers: sample SD across runs. Dots: single runs."
    figures = {}

    def run_values(method, key):
        return [by_run[i][key] for i in methods[method]["run_ids"]]

    figures["returns.svg"] = plots.bar_chart(
        f"Mean return on shared evaluation episodes ({summary['phase']})", "Mean undiscounted return",
        [_bar(m, v["mean_return"], points=run_values(m, "mean_return")) for m, v in methods.items()],
        note=runs_note,
    )
    figures["success_rate.svg"] = plots.bar_chart(
        f"Success rate on shared evaluation episodes ({summary['phase']})", "Success rate",
        [_bar(m, v["success_rate"], points=run_values(m, "success_rate")) for m, v in methods.items()],
        y_range=(0.0, 1.0), note=runs_note, value_format="{:.0%}",
    )
    time_bars = []
    for method, m in methods.items():
        solve = [by_run[i]["training_seconds"] for i in m["run_ids"]]
        name = "solve" if method == "value_iteration" else "training"
        time_bars.append(_bar(method, m["training_seconds"], [LABELS[method], f"({name})"], points=solve))
        if m["model_build_seconds"]:
            build = [by_run[i]["model_build_seconds"] for i in m["run_ids"]]
            time_bars.append(
                _bar(method, m["model_build_seconds"], [LABELS[method], "(model build)"],
                     color="#7FB3D9", points=build)
            )
    figures["training_time.svg"] = plots.bar_chart(
        f"Training cost ({summary['phase']})", "Seconds (log scale)", time_bars, y_log=True,
        note=runs_note, value_format="{:.4f}",
    )
    axes = {
        "value_iteration": ("Bellman residual by sweep", "Sweep", "Bellman residual", 1),
        "q_learning": ("Q-learning training return", "Training episode", "Episode return", SMOOTHING_WINDOW),
        "reinforce": ("REINFORCE training return", "Training episode", "Episode return", SMOOTHING_WINDOW),
    }
    for method, m in methods.items():
        title, x_label, y_label, window = axes[method]
        series, shown = [], list(m["plot_inputs"].items())
        if method == "value_iteration":
            shown = shown[:1]
        for i, (run_id, data) in enumerate(shown):
            ys = moving_average(data["values"], window) if window > 1 else data["values"]
            seed = by_run[run_id]["training_seed"]
            series.append({"label": f"run {i + 1}" + (f" (seed {seed})" if seed is not None else ""),
                           "xs": list(range(1, len(ys) + 1)), "ys": ys,
                           "color": COLORS[method], "dash": plots.DASHES[i % len(plots.DASHES)]})
        note = (f"{SMOOTHING_WINDOW}-episode moving average of training returns (exploration included)."
                if window > 1 else "All Value Iteration solves give the same residual curve; one is shown.")
        figures[f"convergence_{method}.svg"] = plots.line_chart(
            f"{title} ({summary['phase']})", x_label, y_label, series, note=note,
            legend="top" if method == "value_iteration" else "bottom",
        )
    return figures


# --------------------------------------------------------------------------- report stage


def report_stage(phase: str, runs_root: Path, out_dir: Path) -> dict:
    freeze = _read_json(runs_root / f"{phase}-freeze.json")
    records = [_read_json(runs_root / run["run_id"] / "record.json") for run in freeze["runs"]]
    summary = summarize(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "series_summary.json", summary)
    (out_dir / "results.md").write_text(results_markdown(summary), encoding="utf-8")
    write_csv(summary, out_dir / "comparison_table.csv")
    for name, svg in make_figures(summary, records).items():
        (out_dir / name).write_text(svg, encoding="utf-8")
    print(f"wrote results to {out_dir}")
    return summary


# --------------------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m haunted.comparison", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/base.json"))
    parser.add_argument("--plan", type=Path, default=None,
                        help="plan JSON (default: experiments/plan.json if it exists, else built-in)")
    parser.add_argument("--runs", type=Path, default=Path("experiments/runs"))
    commands = parser.add_subparsers(dest="command", required=True)
    seeds = commands.add_parser("seeds", help="release the final seed list once")
    seeds.add_argument("--out", type=Path, default=Path("experiments/final_seeds.json"))
    seeds.add_argument("--start", type=int, default=FIRST_FINAL_SEED)
    for name in ("train", "evaluate", "report"):
        sub = commands.add_parser(name)
        sub.add_argument("--phase", choices=PHASES, required=True)
        if name == "train":
            sub.add_argument("--force", action="store_true", help="retrain and refreeze")
        if name == "evaluate":
            sub.add_argument("--seeds", type=Path, default=None)
        if name == "report":
            sub.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    plan_path = args.plan or (Path("experiments/plan.json") if Path("experiments/plan.json").exists() else None)
    try:
        if args.command == "seeds":
            if args.out.exists():
                raise FreezeError(f"{args.out} already exists; the final list is released once")
            payload = write_final_seeds(args.out, generate_final_seeds(config, args.start), config)
            print(f"released {payload['count']} seeds {payload['seeds'][0]}..{payload['seeds'][-1]} "
                  f"to {args.out} (sha256 {payload['seeds_sha256'][:12]})")
        elif args.command == "train":
            train_stage(config, args.config, load_plan(plan_path), args.phase, args.runs, force=args.force)
        elif args.command == "evaluate":
            evaluate_stage(config, args.config, load_plan(plan_path), args.phase, args.runs, args.seeds)
        else:
            report_stage(args.phase, args.runs, args.out or Path("experiments/results") / args.phase)
    except (FreezeError, ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
