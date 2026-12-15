from dataclasses import replace
from pathlib import Path

import pytest

from haunted.agents.reinforce import ReinforceHyperparameters
from haunted.config import load_config
from haunted.environment import HauntedHouseEnv
from haunted.reinforce_curriculum import CurriculumEnvironment, escape_route, run_pilot


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.json"


def test_curriculum_starts_near_escape_then_returns_to_original_start():
    config = load_config(CONFIG)
    env = HauntedHouseEnv(config)
    initial = env.reset(seed=101)
    route = escape_route(env)
    assert len(route) == 14
    curriculum = CurriculumEnvironment(env, route, stage_episodes=1)

    near_exit = curriculum.reset(seed=101)
    assert near_exit.collected_mask == 1
    assert near_exit != initial
    outcome = curriculum.step(route[-1])
    assert outcome.success and outcome.reward == 99

    for _ in range(len(route) - 2):
        assert curriculum.reset(seed=101) != initial
    assert curriculum.reset(seed=101) == initial
    assert curriculum.reset(seed=101) == initial


def test_escape_route_respects_episode_limit():
    config = replace(load_config(CONFIG), max_steps=13)
    with pytest.raises(ValueError, match="episode limit"):
        escape_route(HauntedHouseEnv(config))


def test_pilot_controls_share_budget_and_standard_evaluation_seeds(tmp_path):
    config = load_config(CONFIG)
    report = run_pilot(config, ReinforceHyperparameters(), stage_episodes=1,
                       ordinary_episodes=1, out=tmp_path)

    assert report["total_episodes_per_run"] == 14
    assert report["phase"] == "pilot"
    assert report["pilot_seeds"] == list(config.evaluation.pilot_seeds)
    assert set(report["summary"]) == {"control", "curriculum"}
    for run in report["runs"]:
        assert [episode["seed"] for episode in run["pilot_episodes"]] == report["pilot_seeds"]
        assert (tmp_path / run["policy_file"]).is_file()
    assert (tmp_path / "pilot_report.json").is_file()
