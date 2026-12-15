"""Train on manor-v1 and evaluate frozen policies on one-factor variants."""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .comparison import METHODS, _train_one, action_rule, git_info, load_frozen_policy, load_plan
from .config import ProjectConfig, load_config
from .environment import Action, HauntedHouseEnv, State, StepResult
from .evaluation import evaluate

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/base.json"
TRAIN_PLAN = ROOT / "experiments/plan_reinforce_success.json"
VARIANT_PLAN = ROOT / "experiments/robustness_plan.json"


@dataclass(frozen=True, slots=True)
class Condition:
    name: str
    start_positions: tuple[tuple[int, int], ...] = ()
    slip_probability: float = 0.0
    key_reward: float | None = None


class RobustnessEnv(HauntedHouseEnv):
    """Apply one evaluation intervention and delegate the game rules to step()."""

    def __init__(self, config: ProjectConfig, condition: Condition) -> None:
        if condition.key_reward is not None:
            config = replace(config, rewards=replace(config.rewards, collectible=condition.key_reward))
        super().__init__(config)
        self.condition = condition
        self.variant_rng = Random()
        self.traces: dict[int, list[dict]] = {}

    def reset(self, *, seed: int) -> State:
        self.variant_rng.seed(f"variant:{self.condition.name}:{seed}")
        if self.condition.start_positions:
            self._initial_state = State(self.variant_rng.choice(self.condition.start_positions))
        state = super().reset(seed=seed)
        self.trace: list[dict] = []
        self.traces[seed] = self.trace
        self.position = state.position
        self.start_position = state.position
        return state

    def step(self, action: Action) -> StepResult:
        executed = action
        if self.condition.slip_probability and self.variant_rng.random() < self.condition.slip_probability:
            perpendicular = ((Action.LEFT, Action.RIGHT) if action in (Action.UP, Action.DOWN)
                             else (Action.UP, Action.DOWN))
            executed = self.variant_rng.choice(perpendicular)
        outcome = super().step(executed)
        self.trace.append({
            "before": self.position,
            "intended": action.name,
            "executed": executed.name,
            "after": outcome.state.position,
            "collected_mask": outcome.state.collected_mask,
            "reward": outcome.reward,
        })
        self.position = outcome.state.position
        return outcome


def inputs():
    config = load_config(CONFIG)
    protocol = json.loads(VARIANT_PLAN.read_text(encoding="utf-8"))
    plan = load_plan(TRAIN_PLAN)
    training_seeds = protocol["training_action_seeds"]
    episode = protocol["evaluation_episode_seeds"]
    seeds = list(range(episode["first"], episode["first"] + episode["count"]))
    if len(set(training_seeds)) != len(training_seeds) or len(training_seeds) < 5:
        raise ValueError("Use at least five distinct training action seeds.")
    if len(seeds) < 100 or set(seeds) & (set(training_seeds) | set(config.evaluation.pilot_seeds)):
        raise ValueError("Use at least 100 evaluation seeds distinct from training and pilot seeds.")
    conditions = []
    for name, values in protocol["conditions"].items():
        settings = dict(values)
        if "start_positions" in settings:
            settings["start_positions"] = tuple(tuple(position) for position in settings["start_positions"])
        conditions.append(Condition(name, **settings))
    if [condition.name for condition in conditions] != ["original", "varied_start", "action_slip", "reduced_key_reward"]:
        raise ValueError("Expected the original condition and the three named variants.")
    if any(sum((bool(c.start_positions), bool(c.slip_probability), c.key_reward is not None)) != int(c.name != "original")
           for c in conditions):
        raise ValueError("Each variant must change exactly one factor.")
    if not 0 < conditions[2].slip_probability < 1:
        raise ValueError("The slip probability must be between zero and one.")
    if any(position not in config.grid.positions(".") for position in conditions[1].start_positions):
        raise ValueError("The alternate starting positions must be ordinary floor cells.")
    plan["methods"]["value_iteration"]["solves"] = len(training_seeds)
    return config, protocol, plan, seeds, conditions


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def plan_digest(path: Path) -> str:
    # The published Windows freeze uses CRLF. Normalize input text to that form on any platform.
    data = path.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8")
    return sha256(data).hexdigest()


def hashes(config: ProjectConfig) -> dict:
    return {"map": config.grid.digest, "base_config": plan_digest(CONFIG), "training_plan": plan_digest(TRAIN_PLAN),
            "robustness_plan": plan_digest(VARIANT_PLAN)}


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def train(output: Path) -> None:
    config, protocol, plan, _, _ = inputs()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "freeze.json"
    bundle = output / "frozen_policies.zip"
    if manifest.exists() or bundle.exists():
        raise ValueError("A policy freeze already exists. Choose a new output directory to train again.")
    records = []
    with TemporaryDirectory() as scratch, ZipFile(bundle, "x", compression=ZIP_DEFLATED) as archive:
        for method in METHODS:
            for seed in protocol["training_action_seeds"]:
                run_id = f"{method}-{seed}"
                # The planner is deterministic. Its labels align solves with the learner run groups.
                outcome = _train_one(method, config, plan, Path(scratch) / run_id,
                                     None if method == "value_iteration" else seed)
                policy_path = outcome["policy_file"]
                member = f"{run_id}.json"
                archive.write(policy_path, member)
                records.append({
                    "method": method, "run_id": run_id, "seed_label": seed, "file": member,
                    "training_action_seed": None if method == "value_iteration" else seed,
                    "policy_sha256": digest(policy_path),
                    "training_budget": outcome["training_budget"],
                    "evaluation_action_rule": action_rule(method, plan),
                })
                print(f"Frozen {run_id}", flush=True)

    write_json(manifest, {
        "schema": 1,
        "source": git_info(ROOT),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "trained_on": "original manor-v1",
        "training_environment_seeds": list(config.evaluation.training_seeds),
        "inputs_sha256": hashes(config),
        "max_steps": config.max_steps,
        "bundle_sha256": digest(bundle),
        "runs": records,
    })


def summarize(rows, conditions):
    runs = []
    for condition in conditions:
        for method in METHODS:
            entries = [row for row in rows if row["condition"] == condition.name and row["method"] == method]
            run_ids = sorted({row["run_id"] for row in entries})
            mean_returns = []
            success_rates = []
            for run_id in run_ids:
                episodes = [row for row in entries if row["run_id"] == run_id]
                mean_returns.append(mean(row["episode_return"] for row in episodes))
                success_rates.append(mean(row["success"] for row in episodes))
            runs.append({
                "condition": condition.name, "method": method,
                "runs": len(run_ids), "episodes": len(entries),
                "escapes": sum(row["success"] for row in entries),
                "mean_return": mean(mean_returns), "return_sd": stdev(mean_returns),
                "success": mean(success_rates), "success_sd": stdev(success_rates),
                "timeouts": sum(row["truncated"] for row in entries),
                "ghost_endings": sum(row["terminated"] and not row["success"] for row in entries),
            })
    original = {row["method"]: row for row in runs if row["condition"] == "original"}
    for row in runs:
        baseline = original[row["method"]]
        row["return_change"] = row["mean_return"] - baseline["mean_return"]
        row["success_change_pp"] = 100 * (row["success"] - baseline["success"])
    return runs


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(output: Path) -> None:
    config, protocol, plan, seeds, conditions = inputs()
    manifest = json.loads((output / "freeze.json").read_text(encoding="utf-8"))
    bundle = output / "frozen_policies.zip"
    if manifest["inputs_sha256"] != hashes(config) or manifest["bundle_sha256"] != digest(bundle):
        raise ValueError("An input or frozen checkpoint changed after the freeze.")
    expected_run_ids = {f"{method}-{seed}" for method in METHODS for seed in protocol["training_action_seeds"]}
    runs = manifest["runs"]
    if len(runs) != len(expected_run_ids) or {run["run_id"] for run in runs} != expected_run_ids:
        raise ValueError("The freeze is missing a policy or contains unexpected policies.")

    rows = []
    failures = {}
    with TemporaryDirectory() as scratch, ZipFile(bundle) as archive:
        for run in runs:
            policy_path = Path(scratch) / run["file"]
            checkpoint = archive.read(run["file"])
            if sha256(checkpoint).hexdigest() != run["policy_sha256"]:
                raise ValueError(f"Policy digest mismatch for {run['run_id']}.")
            policy_path.write_bytes(checkpoint)
            for condition in conditions:
                policy = load_frozen_policy(run["method"], policy_path, plan)
                env = RobustnessEnv(config, condition)
                result = evaluate(env, policy, seeds=seeds, max_steps=config.max_steps)
                for episode in result.episodes:
                    trace = env.traces[episode.seed]
                    summary = asdict(episode)
                    summary.pop("elapsed_seconds")
                    row = {"condition": condition.name, "method": run["method"], "run_id": run["run_id"],
                           "training_seed_label": run["seed_label"], **summary,
                           "start_row": trace[0]["before"][0], "start_col": trace[0]["before"][1],
                           "slips": sum(step["intended"] != step["executed"] for step in trace)}
                    rows.append(row)
                    if not episode.success and condition.name in {"varied_start", "action_slip"}:
                        category = condition.name
                        last = trace[-1]
                        is_slip = last["intended"] != last["executed"]
                        if category not in failures or (category == "action_slip" and is_slip
                                                       and not failures[category]["last_action_slipped"]):
                            failures[category] = {"episode": row, "last_action_slipped": is_slip, "steps": trace}
    write_rows(output / "episodes.csv", rows)
    write_rows(output / "summary.csv", summarize(rows, conditions))
    write_json(output / "failure_cases.json", failures)
    write_json(output / "evaluation.json", {
        "source": git_info(ROOT),
        "freeze_sha256": digest(output / "freeze.json"), "seeds": seeds, "max_steps": config.max_steps,
        "conditions": [asdict(condition) for condition in conditions],
        "episode_count": len(rows), "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/results/robustness")
    args = parser.parse_args()
    if args.stage == "train":
        train(args.out)
    else:
        score(args.out)


if __name__ == "__main__":
    main()
