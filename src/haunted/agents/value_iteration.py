
"""Value Iteration agent with Bellman residual tracking.

Solves the haunted-house MDP using the planner transition model.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from ..config import ProjectConfig, load_config
from ..environment import Action, State
from ..planner import HauntedPlanner


ACTIONS = tuple(Action)


@dataclass(frozen=True)
class ValueIterationResult:
    policy: dict[State, Action]
    values: dict[State, float]
    residuals: tuple[float, ...]
    sweeps: int
    gamma: float
    theta: float
    num_states: int
    model_seconds: float
    solve_seconds: float


def value_iteration(
    config: ProjectConfig,
    *,
    gamma: float = 0.99,
    theta: float = 1e-8,
    max_sweeps: int = 10_000,
) -> ValueIterationResult:
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1]")
    if theta <= 0:
        raise ValueError("theta must be positive")
    if max_sweeps < 1:
        raise ValueError("max_sweeps must be at least 1")

    started = perf_counter()
    planner = HauntedPlanner(config)
    states = planner.states()
    index = planner.state_index

    table = [
        [
            tuple(
                (
                    t.probability,
                    index[t.result.state],
                    t.result.reward,
                )
                for t in planner.transitions(state, action)
            )
            for action in ACTIONS
        ]
        for state in states
    ]
    model_seconds = perf_counter() - started

    def q_value(outcomes, values):
        return sum(
            probability * (reward + gamma * values[next_state])
            for probability, next_state, reward in outcomes
        )

    started = perf_counter()
    values = [0.0] * len(states)
    residuals = []

    for _ in range(max_sweeps):
        new_values = [
            max(q_value(outcomes, values) for outcomes in row)
            for row in table
        ]

        residual = max(
            abs(new - old)
            for new, old in zip(new_values, values)
        )

        values = new_values
        residuals.append(residual)

        if residual < theta:
            break
    else:
        raise RuntimeError(
            f"Value Iteration did not converge in {max_sweeps} sweeps"
        )

    solve_seconds = perf_counter() - started

    policy = {}

    for state, row in zip(states, table):
        action_values = [
            q_value(outcomes, values) for outcomes in row
        ]
        policy[state] = ACTIONS[action_values.index(max(action_values))]

    return ValueIterationResult(
        policy=policy,
        values=dict(zip(states, values)),
        residuals=tuple(residuals),
        sweeps=len(residuals),
        gamma=gamma,
        theta=theta,
        num_states=len(states),
        model_seconds=model_seconds,
        solve_seconds=solve_seconds,
    )


def _state_to_json(state: State) -> dict:
    return {
        "position": list(state.position),
        "collected_mask": state.collected_mask,
        "hazard_phase": state.hazard_phase,
    }


def save_result(
    result: ValueIterationResult,
    config: ProjectConfig,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = {
        "agent": "value_iteration",
        "map_id": config.grid.map_id,
        "map_digest": config.grid.digest,
        "policy": [
            {
                "state": _state_to_json(state),
                "action": action.name,
            }
            for state, action in result.policy.items()
        ],
    }

    log = {
        "agent": "value_iteration",
        "map_id": config.grid.map_id,
        "hyperparameters": {
            "gamma": result.gamma,
            "theta": result.theta,
        },
        "num_states": result.num_states,
        "sweeps": result.sweeps,
        "final_residual": result.residuals[-1],
        "residual_by_sweep": list(result.residuals),
        "model_seconds": result.model_seconds,
        "solve_seconds": result.solve_seconds,
        "start_value": result.values[
            State(config.grid.positions("S")[0])
        ],
    }

    (out_dir / "policy.json").write_text(
        json.dumps(policy, indent=2),
        encoding="utf-8",
    )
    (out_dir / "training_log.json").write_text(
        json.dumps(log, indent=2),
        encoding="utf-8",
    )


def load_policy(path: Path) -> dict[State, Action]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    return {
        State(
            tuple(item["state"]["position"]),
            item["state"]["collected_mask"],
            item["state"]["hazard_phase"],
        ): Action[item["action"]]
        for item in data["policy"]
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve the haunted house with Value Iteration."
    )
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--theta", type=float, default=1e-8)
    parser.add_argument("--out", default="artifacts/value_iteration")
    args = parser.parse_args()

    config = load_config(args.config)
    result = value_iteration(
        config,
        gamma=args.gamma,
        theta=args.theta,
    )
    save_result(result, config, Path(args.out))

    print(
        f"states={result.num_states} sweeps={result.sweeps} "
        f"final_residual={result.residuals[-1]:.3e}"
    )
    print(
        f"model_seconds={result.model_seconds:.6f} "
        f"solve_seconds={result.solve_seconds:.6f}"
    )
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
