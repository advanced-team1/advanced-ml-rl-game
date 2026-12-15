from pathlib import Path

import pytest

from haunted.agents.reinforce import ReinforceAgent, ReinforceHyperparameters
from haunted.config import load_config
from haunted.environment import Action, HauntedHouseEnv, State
from haunted.reinforce_diagnosis import exact_outcome, first_key, run_pilot


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "base.json"


def test_discounted_start_update_applies_timestep_weight_without_length_division():
    agent = ReinforceAgent(
        actions=(Action.UP, Action.RIGHT),
        params=ReinforceHyperparameters(learning_rate=0.1, gamma=0.5),
    )
    early, late = State((1, 1)), State((1, 2))
    agent.update_episode(
        [(early, Action.UP, 0), (late, Action.RIGHT, 2)],
        discounted_objective=True,
    )
    # Early G=1 and late G=2, with gamma^1 applied to the latter.
    assert agent.logits[early] == pytest.approx({Action.UP: 0.05, Action.RIGHT: -0.05})
    assert agent.logits[late] == pytest.approx({Action.UP: -0.05, Action.RIGHT: 0.05})


def test_legacy_update_remains_the_default():
    agent = ReinforceAgent(
        actions=(Action.UP, Action.RIGHT),
        params=ReinforceHyperparameters(learning_rate=0.1, gamma=0.5),
    )
    early, late = State((1, 1)), State((1, 2))
    agent.update_episode([(early, Action.UP, 0), (late, Action.RIGHT, 2)])
    assert agent.logits[early] == pytest.approx({Action.UP: 0.025, Action.RIGHT: -0.025})
    assert agent.logits[late] == pytest.approx({Action.UP: -0.05, Action.RIGHT: 0.05})


def test_exact_audit_respects_terminal_actions_and_never_updates_policy():
    config = load_config(CONFIG)
    candidate = ReinforceAgent()
    actual = exact_outcome(config, candidate, state=State((5, 3), 1), steps_left=1,
                           first_action=Action.RIGHT)

    assert actual.ghost_probability == 1
    assert actual.mean_return == -31
    assert actual.success_probability == actual.timeout_probability == 0
    assert not candidate.logits


def test_exact_audit_matches_known_deterministic_escape():
    config = load_config(CONFIG)
    actions = [Action.DOWN] * 4 + [Action.UP] * 2 + [Action.RIGHT] * 6 + [Action.UP] * 2
    env = HauntedHouseEnv(config)
    initial = env.reset(seed=101)
    state = initial
    candidate = ReinforceAgent()
    for action in actions:
        candidate.logits[state] = {move: 0 if move == action else -1_000 for move in Action}
        state = env.step(action).state
    outcome = exact_outcome(config, candidate)

    assert outcome.success_probability == 1 and outcome.mean_return == 116
    assert first_key(config) == (State((5, 1), 1), 4)
    timeout = exact_outcome(config, candidate, state=initial, steps_left=1)
    assert timeout.timeout_probability == 1 and timeout.mean_return == -1


def test_pilot_keeps_budget_seeds_and_game_rules_identical_between_variants(tmp_path):
    config = load_config(CONFIG)
    report = run_pilot(
        config, ReinforceHyperparameters(), warmup=1, finetune=2, learning_rate=0.0005,
        baseline_path=ROOT / "artifacts" / "reinforce_state_baseline_policy.json", out=tmp_path,
    )
    assert report["max_steps"] == 80 and report["episodes_per_run"] == 3
    assert report["phase"] == "pilot"
    assert set(report["summary"]) == {"legacy_return", "corrected_return", "success_then_return"}
    for record in report["runs"]:
        assert sum(stage["episodes"] for stage in record["stages"]) == 3
        assert [episode["seed"] for episode in record["pilot_episodes"]] == report["pilot_seeds"]
        assert (tmp_path / record["policy_file"]).is_file()
    comparison = {record["variant"]: [stage["training_signal"] for stage in record["stages"]]
                  for record in report["runs"]}
    assert comparison["corrected_return"] == ["return", "return"]
    assert comparison["success_then_return"] == ["success", "return"]
    assert (tmp_path / "pilot_report.json").is_file()
