
from pathlib import Path

from haunted.config import load_config
from haunted.environment import Action, HauntedHouseEnv, State
from haunted.transition_model import HauntedHouseTransitionModel
from haunted.agents.value_iteration import train
from haunted.evaluation import evaluate


ROOT = Path(__file__).resolve().parents[1]


def create_model():
    config = load_config(ROOT / "configs" / "base.json")
    env = HauntedHouseEnv(config)
    model = HauntedHouseTransitionModel(env)
    return config, env, model


def test_model_enumerates_all_states():
    config, env, model = create_model()

    expected = len(config.grid.positions(".") +
                   config.grid.positions("S") +
                   config.grid.positions("C") +
                   config.grid.positions("G") +
                   config.grid.positions("E"))

    assert len(tuple(model.states())) == expected * 2


def test_transitions_match_shared_environment_rules():
    _, env, model = create_model()

    for state in model.states():
        row, col = state.position
        tile = env.config.grid.rows[row][col]

        if tile in ("G", "E"):
            continue

        for action in Action:
            transitions = model.transitions(state, action)

            assert len(transitions) == 1
            assert transitions[0].probability == 1.0
            assert transitions[0].result == env.resolve_action(state, action)


def test_terminal_states_have_no_outgoing_transitions():
    _, _, model = create_model()

    ghost = State((4, 5))
    exit_state = State((1, 7), collected_mask=1)

    for action in Action:
        assert model.transitions(ghost, action) == ()
        assert model.transitions(exit_state, action) == ()


def test_value_iteration_converges():
    _, _, model = create_model()

    result = train(
        model,
        discount=0.95,
        tolerance=0.0001,
        max_sweeps=1000,
    )

    assert len(result.convergence) > 0
    assert result.convergence[-1].value <= 0.0001
    assert result.convergence_metric == "bellman_residual"


def test_value_iteration_policy_succeeds():
    config, env, model = create_model()

    result = train(
        model,
        discount=0.95,
        tolerance=0.0001,
        max_sweeps=1000,
    )

    evaluation = evaluate(
        env,
        result.policy,
        seeds=config.evaluation.pilot_seeds,
        max_steps=config.max_steps,
    )

    assert evaluation.success_rate == 1.0
    assert evaluation.mean_return == 116.0
