"""Value Iteration agent (Phase 2, Member 2).

Solves the haunted-house MDP exactly with the planner transition model.

    V_{k+1}(s) = max_a  sum_{s'} P(s' | s, a) * [ R(s, a, s') + gamma * V_k(s') ]

Every sweep updates all states from the previous sweep's values (synchronous).
Training stops when the Bellman residual  max_s |V_{k+1}(s) - V_k(s)|  < theta.
Model cost (planner + transition table) and solve cost are timed separately.

Run from the repository root (with PYTHONPATH pointing at src):
    python -m haunted.agents.value_iteration --config configs/base.json
"""

import argparse
from dataclasses import dataclass
import json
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
    residuals: tuple[float, ...]  # Bellman residual after each sweep
    sweeps: int
    gamma: float
    theta: float
    num_states: int
    model_seconds: float  # build planner + transition table
    solve_seconds: float  # the sweeps only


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

    # ---- model cost: enumerate states and tabulate every (state, action) outcome
    started = perf_counter()
    planner = HauntedPlanner(config)
    states = planner.states()
    index = planner.state_index
    table = [
        [
            tuple(
                (t.probability, index[t.result.state], t.result.reward)
                for t in planner.transitions(state, action)
            )
            for action in ACTIONS
        ]
        for state in states
    ]
    model_seconds = perf_counter() - started

    # ---- solve cost: Bellman sweeps
    def q_value(outcomes, values):
        return sum(p * (reward + gamma * values[nxt]) for p, nxt, reward in outcomes)

    started = perf_counter()
    values = [0.0] * len(states)
    residuals: list[float] = []
    for _ in range(max_sweeps):
        new_values = [max(q_value(o, values) for o in row) for row in table]
        residual = max(abs(new - old) for new, old in zip(new_values, values))
        values = new_values
        residuals.append(residual)
        if residual < theta:
            break
    else:
        raise RuntimeError(f"Value Iteration did not converge in {max_sweeps} sweeps")
    solve_seconds = perf_counter() - started

    # ---- greedy policy; ties go to the first action in Action order (UP, RIGHT, DOWN, LEFT)
    policy = {}
    for state, row in zip(states, table):
        q = [q_value(o, values) for o in row]
        policy[state] = ACTIONS[q.index(max(q))]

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


def save_result(result: ValueIterationResult, config: ProjectConfig, out_dir: Path) -> None:
    """Write policy.json (the frozen policy) and training_log.json (sweeps, residuals, timings)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = {
        "agent": "value_iteration",
        "map_id": config.grid.map_id,
        "map_digest": config.grid.digest,
        "policy": [
            {"state": _state_to_json(s), "action": a.name} for s, a in result.policy.items()
        ],
    }
    log = {
        "agent": "value_iteration",
        "map_id": config.grid.map_id,
        "hyperparameters": {"gamma": result.gamma, "theta": result.theta},
        "num_states": result.num_states,
        "sweeps": result.sweeps,
        "final_residual": result.residuals[-1],
        "residual_by_sweep": list(result.residuals),
        "model_seconds": result.model_seconds,
        "solve_seconds": result.solve_seconds,
        "start_value": result.values[State(config.grid.positions("S")[0])],
    }
    (out_dir / "policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    (out_dir / "training_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


def load_policy(path: Path) -> dict[State, Action]:
    """Read a policy.json written by save_result."""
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
    parser = argparse.ArgumentParser(description="Solve the haunted house with Value Iteration.")
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--theta", type=float, default=1e-8)
    parser.add_argument("--out", default="artifacts/value_iteration")
    args = parser.parse_args()

    config = load_config(args.config)
    result = value_iteration(config, gamma=args.gamma, theta=args.theta)
    save_result(result, config, Path(args.out))
    print(f"states={result.num_states} sweeps={result.sweeps} "
          f"final_residual={result.residuals[-1]:.3e}")
    print(f"model_seconds={result.model_seconds:.6f} solve_seconds={result.solve_seconds:.6f}")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
