
"""Value Iteration tests (Member 2 and Member 4)."""

from pathlib import Path

from haunted.config import load_config
from haunted.environment import Action, HauntedHouseEnv, State
from haunted.planner import HauntedPlanner
from haunted.agents.value_iteration import (
    ACTIONS,
    load_policy,
    save_result,
    value_iteration,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "base.json"


def create_config():
    return load_config(CONFIG_PATH)


def test_value_iteration_converges():
    config = create_config()
    result = value_iteration(config, gamma=0.99, theta=1e-8)

    assert result.sweeps > 0
    assert result.residuals[-1] < result.theta
    assert len(result.residuals) == result.sweeps


def test_value_iteration_start_value():
    config = create_config()
    result = value_iteration(config)

    start_state = State(config.grid.positions("S")[0])

    assert abs(result.values[start_state] - 103.73565357679462) < 1e-6


def test_undiscounted_start_value():
    config = create_config()
    planner = HauntedPlanner(config)

    result = value_iteration(config, gamma=1.0)

    assert abs(result.values[planner.initial_state] - 116.0) < 1e-6


def test_policy_is_greedy():
    config = create_config()
    result = value_iteration(config)

    assert result.policy

    for state, action in result.policy.items():
        assert action in ACTIONS


def test_policy_is_greedy_wrt_values():
    config = create_config()
    planner = HauntedPlanner(config)
    result = value_iteration(config)
    gamma = result.gamma

    for state, action in result.policy.items():
        if planner.is_terminal(state):
            continue

        q_values = {}

        for candidate in ACTIONS:
            outcomes = planner.transitions(state, candidate)
            q_values[candidate] = sum(
                transition.probability
                * (
                    transition.result.reward
                    + gamma
                    * result.values[transition.result.state]
                )
                for transition in outcomes
            )

        assert abs(q_values[action] - max(q_values.values())) < 1e-8


def test_policy_succeeds_in_environment():
    config = create_config()
    result = value_iteration(config)
    env = HauntedHouseEnv(config)

    for seed in config.evaluation.pilot_seeds:
        state = env.reset(seed=seed)
        outcome = None
        total_reward = 0.0

        for _ in range(config.max_steps):
            outcome = env.step(result.policy[state])
            total_reward += outcome.reward
            state = outcome.state

            if outcome.terminated or outcome.truncated:
                break

        assert outcome is not None
        assert outcome.terminated
        assert outcome.success


def test_policy_wins_in_real_environment():
    config = create_config()
    result = value_iteration(config)
    env = HauntedHouseEnv(config)

    seeds = (
        config.evaluation.training_seeds
        + config.evaluation.pilot_seeds
    )

    for seed in seeds:
        state = env.reset(seed=seed)
        outcome = None
        total_reward = 0.0

        for _ in range(config.max_steps):
            outcome = env.step(result.policy[state])
            total_reward += outcome.reward
            state = outcome.state

            if outcome.terminated or outcome.truncated:
                break

        assert outcome is not None
        assert outcome.success
        assert abs(total_reward - 116.0) < 1e-8


def test_save_and_load_policy(tmp_path):
    config = create_config()
    result = value_iteration(config)

    save_result(result, config, tmp_path)

    assert (tmp_path / "policy.json").exists()
    assert (tmp_path / "training_log.json").exists()

    loaded_policy = load_policy(tmp_path / "policy.json")

    assert loaded_policy == result.policy


def test_rejects_bad_hyperparameters():
    config = create_config()

    import pytest

    with pytest.raises(ValueError):
        value_iteration(config, gamma=0.0)

    with pytest.raises(ValueError):
        value_iteration(config, theta=0)

    with pytest.raises(ValueError):
        value_iteration(config, max_sweeps=0)
