from dataclasses import replace
from pathlib import Path

import pytest

from haunted.config import load_config
from haunted.environment import Action, HauntedHouseEnv
from haunted.rendering import GameRenderer

pygame = pytest.importorskip("pygame")
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.json"
TILE = 32


@pytest.fixture
def frame():
    config = load_config(CONFIG)
    pygame.font.init()
    renderer = GameRenderer(config.grid, TILE)
    surface = pygame.Surface(renderer.size)
    yield config, renderer, surface
    pygame.font.quit()


def advance(env, actions):
    for action in actions:
        outcome = env.step(action)
    return outcome


def test_moves_agent_and_removes_key_from_the_frame(frame):
    config, renderer, surface = frame
    env = HauntedHouseEnv(config)
    renderer.draw(surface, env.reset(seed=101))
    start = (TILE + TILE // 2, TILE + TILE // 2)
    key_corner = (TILE + 3, 5 * TILE + 3)
    exit_corner = (7 * TILE + 3, TILE + 3)
    assert surface.get_at(start) == pygame.Color("#f2f4fb")
    assert surface.get_at(key_corner) == pygame.Color("#bc8e38")
    assert surface.get_at(exit_corner) == pygame.Color("#785b43")

    outcome = advance(env, [Action.DOWN] * 4)
    renderer.draw(surface, outcome.state, outcome=outcome)
    assert surface.get_at(start) != pygame.Color("#f2f4fb")
    assert surface.get_at((TILE + TILE // 2, 5 * TILE + TILE // 2)) == pygame.Color("#f2f4fb")
    assert surface.get_at(key_corner) == pygame.Color("#17212f")
    assert surface.get_at(exit_corner) == pygame.Color("#3a8f50")

    renderer.draw(surface, env.reset(seed=101))
    assert surface.get_at(key_corner) == pygame.Color("#bc8e38")
    assert surface.get_at(exit_corner) == pygame.Color("#785b43")


@pytest.mark.parametrize(("moves", "cap", "status", "tint"), [
    ([Action.DOWN] * 4 + [Action.UP] * 2 + [Action.RIGHT] * 6 + [Action.UP] * 2,
     80, (True, False, True), "#24563c"),
    ([Action.DOWN] * 2 + [Action.RIGHT] * 4 + [Action.DOWN],
     80, (True, False, False), "#643550"),
    ([Action.UP], 1, (False, True, False), "#684b2d"),
])
def test_draws_distinct_terminal_and_time_limit_frames(frame, moves, cap, status, tint):
    config, renderer, surface = frame
    env = HauntedHouseEnv(replace(config, max_steps=cap))
    env.reset(seed=101)
    outcome = advance(env, moves)
    assert (outcome.terminated, outcome.truncated, outcome.success) == status
    assert GameRenderer._status(outcome.state, outcome)[0] in {
        "Escaped!", "Caught by a ghost", "Time limit reached"
    }

    renderer.draw(surface, outcome.state, outcome=outcome)
    assert surface.get_at((0, len(config.grid.rows) * TILE + 1)) == pygame.Color(tint)
    if outcome.terminated and not outcome.success:
        row, col = outcome.state.position
        assert surface.get_at((col * TILE + 3, row * TILE + 3)) == pygame.Color("#744b91")
