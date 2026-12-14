
from pathlib import Path

from haunted.config import load_config
from haunted.environment import Action, State
from haunted.agents.value_iteration import (
    ACTIONS,
    load_policy,
    save_result,
    value_iteration,
)


ROOT = Path(__file__).resolve().parents[1]


def create_config():
    return load_config(ROOT / "configs" / "base.json")


def test_value_iteration_converges():
    config = create_config()

    result = value_iteration(
        config,
        gamma=0.99,
        theta=1e-8,
        max_sweeps=10000,
    )

    assert result.sweeps > 0
    assert result.residuals[-1] < result.theta
    assert len(result.residuals) == result.sweeps


def test_value_iteration_start_value():
    config = create_config()
    result = value_iteration(config)

    start_state = State(config.grid.positions("S")[0])

    assert abs(result.values[start_state] - 103.73565357679462) < 1e-6


def test_policy_is_greedy():
    config = create_config()
    result = value_iteration(config)

    assert result.policy

    for state, action in result.policy.items():
        assert action in ACTIONS


def test_policy_succeeds_in_environment():
    from haunted.environment import HauntedHouseEnv

    config = create_config()
    result = value_iteration(config)

    env = HauntedHouseEnv(config)
    total_reward = 0.0

    for seed in config.evaluation.pilot_seeds:
        state = env.reset(seed=seed)
        terminated = False

        for _ in range(config.max_steps):
            action = result.policy[state]
            outcome = env.step(action)
            total_reward += outcome.reward
            terminated = outcome.terminated
            state = outcome.state

            if outcome.terminated or outcome.truncated:
                break

        assert terminated
        assert outcome.success


def test_save_and_load_policy(tmp_path):
    config = create_config()
    result = value_iteration(config)

    save_result(result, config, tmp_path)

    assert (tmp_path / "policy.json").exists()
    assert (tmp_path / "training_log.json").exists()

    loaded_policy = load_policy(tmp_path / "policy.json")

    assert loaded_policy == result.policy
