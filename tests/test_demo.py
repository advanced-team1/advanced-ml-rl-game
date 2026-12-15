from pathlib import Path
import sys

import pytest

from haunted.config import load_config
from haunted.demo import POLICY_FILES, DemoSession, load_replay_policy
from haunted.environment import Action, HauntedHouseEnv
from haunted.evaluation import evaluate
from haunted import rendering


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "base.json"


def test_manual_session_keeps_score_and_reset_clears_it():
    config = load_config(CONFIG)
    session = DemoSession(HauntedHouseEnv(config), 201)
    start = session.state

    assert session.advance(Action.UP)
    assert session.state == start
    assert session.steps == 1 and session.total_reward == -11
    for _ in range(4):
        assert session.advance(Action.DOWN)
    assert session.state.collected_mask == 1
    assert session.steps == 5 and session.total_reward == 15

    session.reset()
    assert session.state == start
    assert session.outcome is None and session.steps == session.total_reward == 0


@pytest.mark.parametrize("agent", POLICY_FILES)
def test_saved_policy_replay_matches_the_shared_evaluator(monkeypatch, agent):
    monkeypatch.chdir(ROOT)
    config = load_config(CONFIG)
    seed = config.evaluation.pilot_seeds[0]
    expected = evaluate(
        HauntedHouseEnv(config), load_replay_policy(agent),
        seeds=[seed], max_steps=config.max_steps,
    ).episodes[0]
    saved = POLICY_FILES[agent]
    session = DemoSession(HauntedHouseEnv(config), seed, load_replay_policy(agent, saved))

    for _ in range(2):
        for _ in range(config.max_steps):
            assert session.advance()
            if session.finished:
                break
        assert session.finished
        assert session.outcome.success == expected.success
        assert session.outcome.truncated == expected.truncated
        assert session.steps == expected.steps
        assert session.total_reward == expected.episode_return
        assert not session.advance()
        session.reset()


@pytest.fixture
def preview(monkeypatch):
    pygame = pytest.importorskip("pygame")
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    frames = []
    timer_calls = []
    original = rendering.GameRenderer.draw

    def record(renderer, surface, state, **kwargs):
        frames.append((state.position, kwargs["detail"]))
        return original(renderer, surface, state, **kwargs)

    monkeypatch.setattr(rendering.GameRenderer, "draw", record)
    monkeypatch.setattr(pygame.time, "set_timer", lambda event, ms: timer_calls.append((event, ms)))

    def run(events, *args):
        feed = iter(events)
        monkeypatch.setattr(pygame.event, "wait", lambda: next(feed))
        monkeypatch.setattr(sys, "argv", ["haunted.rendering", *args])
        rendering.main()
        assert not pygame.display.get_init()
        return frames, timer_calls

    return pygame, run


def test_preview_uses_arrow_and_wasd_keys_and_can_restart(preview):
    pygame, run = preview
    keys = [pygame.K_RIGHT, pygame.K_d, pygame.K_r, pygame.K_ESCAPE]
    frames, timers = run([pygame.event.Event(pygame.KEYDOWN, key=key) for key in keys])

    assert [position for position, _ in frames] == [(1, 1), (1, 2), (1, 3), (1, 1)]
    assert frames[2][1] == "Keyboard | Moves 2 | Return -2"
    assert frames[3][1] == "Keyboard | Moves 0 | Return +0"
    assert not timers


def test_replay_timer_obeys_pause_resume_and_restart(preview, monkeypatch):
    pygame, run = preview
    tick = pygame.USEREVENT
    monkeypatch.setattr(pygame.event, "custom_type", lambda: tick)

    def key(code):
        return pygame.event.Event(pygame.KEYDOWN, key=code)

    frames, timers = run([
        pygame.event.Event(tick), key(pygame.K_SPACE), pygame.event.Event(tick),
        key(pygame.K_SPACE), pygame.event.Event(tick), key(pygame.K_r),
        pygame.event.Event(tick), key(pygame.K_ESCAPE),
    ], "--agent", "q-learning", "--step-ms", "150")

    assert timers == [(tick, 150)]
    assert [position for position, _ in frames] == [(1, 1), (2, 1), (2, 1), (2, 1),
                                                     (3, 1), (1, 1), (2, 1)]
    assert "(paused)" in frames[2][1]
    assert "(paused)" not in frames[3][1]
    assert frames[-1][1] == "Q-learning | Moves 1 | Return -1"


def test_default_reinforce_replay_escapes_on_documented_seed(preview, monkeypatch):
    pygame, run = preview
    tick = pygame.USEREVENT
    monkeypatch.setattr(pygame.event, "custom_type", lambda: tick)
    config = load_config(CONFIG)
    events = [pygame.event.Event(tick) for _ in range(config.max_steps)]
    events.append(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))

    frames, _ = run(events, "--agent", "reinforce", "--seed", "301")

    assert frames[-1] == (config.grid.positions("E")[0], "REINFORCE | Moves 16 | Return +94")
