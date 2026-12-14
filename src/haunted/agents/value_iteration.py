
"""Value Iteration with Bellman residual tracking."""

import ast
import json
import re
from pathlib import Path
from random import Random
from time import perf_counter

from ..config import ProjectConfig
from ..environment import Action, HauntedHouseEnv, State, TransitionModel
from ..transition_model import HauntedHouseTransitionModel
from ..training import ConvergencePoint, TrainingResult


ACTIONS = tuple(Action)


class ValueIterationPolicy:
    """Greedy policy extracted from the learned state values."""

    def __init__(self, actions: dict[State, Action]) -> None:
        self.actions = actions

    def __call__(self, state: State, rng: Random, /) -> Action:
        return self.actions.get(state, Action.UP)


class ValueIterationResult:
    def __init__(
        self,
        policy,
        values,
        residuals,
        sweeps,
        gamma,
        theta,
        num_states,
    ) -> None:
        self.policy = policy
        self.values = values
        self.residuals = residuals
        self.sweeps = sweeps
        self.gamma = gamma
        self.theta = theta
        self.num_states = num_states


def value_iteration(
    config: ProjectConfig,
    gamma: float = 0.99,
    theta: float = 1e-8,
    max_sweeps: int = 10000,
) -> ValueIterationResult:
    """Run synchronous value iteration for a project configuration."""

    if not 0 <= gamma < 1:
        raise ValueError("gamma must be between 0 and 1")
    if theta <= 0:
        raise ValueError("theta must be positive")
    if max_sweeps < 1:
        raise ValueError("max_sweeps must be at least 1")

    env = HauntedHouseEnv(config)
    model = HauntedHouseTransitionModel(env)
    states = tuple(model.states())

    if not states:
        raise ValueError("Transition model contains no states.")

    values = {state: 0.0 for state in states}
    residuals: list[float] = []

    for sweep in range(1, max_sweeps + 1):
        updated_values: dict[State, float] = {}

        for state in states:
            action_values: list[float] = []

            for action in ACTIONS:
                outcomes = model.transitions(state, action)
                expected_value = 0.0

                for transition in outcomes:
                    result = transition.result
                    future_value = (
                        0.0
                        if result.terminated or result.truncated
                        else values[result.state]
                    )
                    expected_value += transition.probability * (
                        result.reward + gamma * future_value
                    )

                if outcomes:
                    action_values.append(expected_value)

            updated_values[state] = max(action_values) if action_values else 0.0

        residual = max(
            abs(updated_values[state] - values[state])
            for state in states
        )
        values = updated_values
        residuals.append(residual)

        if residual <= theta:
            break

    policy: dict[State, Action] = {}

    for state in states:
        best_action: Action | None = None
        best_value = float("-inf")

        for action in ACTIONS:
            outcomes = model.transitions(state, action)
            if not outcomes:
                continue

            action_value = sum(
                transition.probability
                * (
                    transition.result.reward
                    + gamma
                    * (
                        0.0
                        if transition.result.terminated
                        or transition.result.truncated
                        else values[transition.result.state]
                    )
                )
                for transition in outcomes
            )

            if action_value > best_value:
                best_value = action_value
                best_action = action

        if best_action is not None:
            policy[state] = best_action

    return ValueIterationResult(
        policy=policy,
        values=values,
        residuals=residuals,
        sweeps=len(residuals),
        gamma=gamma,
        theta=theta,
        num_states=len(states),
    )


def save_result(result: ValueIterationResult, config: ProjectConfig, out_dir) -> None:
    """Save the learned policy and Bellman residual log."""

    del config
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy_data = {
        str(state): action.name
        for state, action in result.policy.items()
    }

    (out_dir / "policy.json").write_text(
        json.dumps(policy_data, indent=2),
        encoding="utf-8",
    )

    log_data = {
        "algorithm": "Value Iteration",
        "gamma": result.gamma,
        "theta": result.theta,
        "sweeps": result.sweeps,
        "num_states": result.num_states,
        "converged": result.residuals[-1] <= result.theta,
        "bellman_residuals": result.residuals,
    }

    (out_dir / "training_log.json").write_text(
        json.dumps(log_data, indent=2),
        encoding="utf-8",
    )


def load_policy(path) -> dict[State, Action]:
    """Load a saved policy and restore State and Action objects."""

    policy_data = json.loads(Path(path).read_text(encoding="utf-8"))
    policy: dict[State, Action] = {}

    for state_text, action_name in policy_data.items():
        match = re.fullmatch(
            r"State\(position=(.+), collected_mask=(\d+), hazard_phase=(\d+)\)",
            state_text,
        )
        if match is None:
            continue

        position = ast.literal_eval(match.group(1))
        state = State(
            position=position,
            collected_mask=int(match.group(2)),
            hazard_phase=int(match.group(3)),
        )
        try:
            policy[state] = Action[action_name]
        except KeyError:
            continue

    return policy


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
