
"""Value Iteration with Bellman residual tracking."""

import json
from pathlib import Path
from random import Random
from time import perf_counter

from ..environment import Action, State, TransitionModel
from ..training import ConvergencePoint, TrainingResult


class ValueIterationPolicy:
    """Greedy policy extracted from the learned state values."""

    def __init__(self, actions: dict[State, Action]) -> None:
        self.actions = actions

    def __call__(self, state: State, rng: Random, /) -> Action:
        return self.actions.get(state, Action.UP)


def train(
    model: TransitionModel,
    *,
    discount: float,
    tolerance: float,
    max_sweeps: int,
) -> TrainingResult:
    """Run synchronous Value Iteration and record residual after each sweep."""

    if not 0 <= discount < 1:
        raise ValueError("discount must be between 0 and 1")

    if tolerance <= 0:
        raise ValueError("tolerance must be positive")

    if max_sweeps < 1:
        raise ValueError("max_sweeps must be at least 1")

    start_time = perf_counter()

    states = tuple(model.states())

    if not states:
        raise ValueError("Transition model contains no states.")

    actions = tuple(Action)

    values = {state: 0.0 for state in states}
    convergence = []

    def action_value(state: State, action: Action) -> float | None:
        outcomes = model.transitions(state, action)

        if not outcomes:
            return None

        expected_value = 0.0

        for transition in outcomes:
            result = transition.result

            future_value = (
                0.0
                if result.terminated or result.truncated
                else values[result.state]
            )

            expected_value += transition.probability * (
                result.reward + discount * future_value
            )

        return expected_value

    # Value Iteration
    for sweep in range(1, max_sweeps + 1):
        updated_values = {}

        for state in states:
            action_values = [
                value
                for action in actions
                if (value := action_value(state, action)) is not None
            ]

            updated_values[state] = (
                max(action_values) if action_values else 0.0
            )

        residual = max(
            abs(updated_values[state] - values[state])
            for state in states
        )

        values = updated_values

        convergence.append(
            ConvergencePoint(index=sweep, value=residual)
        )

        if residual <= tolerance:
            break

    # Extract the greedy policy using the final state values.
    policy_actions = {}

    for state in states:
        best_action = None
        best_value = float("-inf")

        for action in actions:
            value = action_value(state, action)

            if value is not None and value > best_value:
                best_value = value
                best_action = action

        if best_action is not None:
            policy_actions[state] = best_action

    elapsed = perf_counter() - start_time

    # Save convergence results.
    out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)

    log_payload = {
        "algorithm": "Value Iteration",
        "convergence_metric": "bellman_residual",
        "hyperparameters": {
            "discount": discount,
            "tolerance": tolerance,
            "max_sweeps": max_sweeps,
        },
        "training_seconds": round(elapsed, 6),
        "total_sweeps": len(convergence),
        "converged": convergence[-1].value <= tolerance,
        "convergence": [
            {
                "index": point.index,
                "value": point.value,
            }
            for point in convergence
        ],
    }

    (out_dir / "value_iteration_results.json").write_text(
        json.dumps(log_payload, indent=2),
        encoding="utf-8",
    )

    return TrainingResult(
        policy=ValueIterationPolicy(policy_actions),
        convergence_metric="bellman_residual",
        convergence=tuple(convergence),
        training_seconds=elapsed,
    )
