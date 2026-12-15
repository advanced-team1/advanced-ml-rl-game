"""Guard the one-factor evaluation interventions."""

from pathlib import Path

from haunted.config import load_config
from haunted.environment import Action, HauntedHouseEnv
from haunted.robustness import Condition, RobustnessEnv


CONFIG = Path(__file__).resolve().parents[1] / "configs/base.json"


def test_alternate_start_is_seeded_and_starts_without_key():
    config = load_config(CONFIG)
    start = RobustnessEnv(config, Condition("start", start_positions=((1, 2), (3, 1))))
    first = start.reset(seed=1301)
    assert first.position in ((1, 2), (3, 1))
    assert first.collected_mask == 0
    assert start.reset(seed=1301) == first


def test_slip_executes_a_perpendicular_action():
    config = load_config(CONFIG)
    env = RobustnessEnv(config, Condition("slip", slip_probability=1.0))
    env.reset(seed=1301)
    env.step(Action.UP)
    assert env.trace[-1]["executed"] in {"LEFT", "RIGHT"}


def test_reduced_bonus_changes_only_the_key_reward():
    config = load_config(CONFIG)
    original = HauntedHouseEnv(config)
    reduced = RobustnessEnv(config, Condition("reward", key_reward=10))
    assert original.reset(seed=1301) == reduced.reset(seed=1301)
    for step in range(4):
        first = original.step(Action.DOWN)
        second = reduced.step(Action.DOWN)
        assert first.state == second.state
        assert first.success == second.success and first.terminated == second.terminated
        assert first.reward - second.reward == (20 if step == 3 else 0)
