"""Play Haunted House Escape or watch a saved policy in Pygame."""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from .config import GridMap, load_config
from .demo import AGENT_LABELS, DemoSession, load_replay_policy
from .environment import Action, HauntedHouseEnv, State, StepResult

if TYPE_CHECKING:
    from pygame import Surface

_TILE_COLORS = {
    "#": "#26344b",
    ".": "#17212f",
    "S": "#388f81",
    "C": "#bc8e38",
    "G": "#744b91",
    "E": "#3a8f50",
}
_LOCKED_EXIT = "#785b43"
_AGENT = "#f2f4fb"
_GRID_OUTLINE = "#101622"
_STATUS_HEIGHT = 44


class GameRenderer:
    """Draw the map, current agent, and episode outcome without stepping the game."""

    def __init__(self, grid: GridMap, tile_size: int) -> None:
        import pygame

        self._pygame = pygame
        self._grid = grid
        self._tile_size = tile_size
        self._board_width = len(grid.rows[0]) * tile_size
        self._board_height = len(grid.rows) * tile_size
        self._key_bits = {
            position: 1 << index for index, position in enumerate(grid.positions("C"))
        }
        self._tile_font = pygame.font.Font(None, max(12, tile_size // 2))
        self._status_font = pygame.font.Font(None, 24)
        self._detail_font = pygame.font.Font(None, 18)

    @property
    def size(self) -> tuple[int, int]:
        return max(260, self._board_width), self._board_height + _STATUS_HEIGHT

    def draw(
        self, surface: "Surface", state: State, *,
        outcome: StepResult | None = None, detail: str | None = None,
    ) -> None:
        """Draw a reset State or the state and outcome returned by env.step()."""
        pygame = self._pygame
        tile = self._tile_size
        surface.fill(_GRID_OUTLINE)

        for row, line in enumerate(self._grid.rows):
            for col, symbol in enumerate(line):
                key_bit = self._key_bits.get((row, col), 0)
                if state.collected_mask & key_bit:
                    symbol = "."
                color = _LOCKED_EXIT if symbol == "E" and not state.collected_mask else _TILE_COLORS[symbol]
                rect = pygame.Rect(col * tile, row * tile, tile, tile)
                pygame.draw.rect(surface, color, rect)
                if tile >= 12:
                    pygame.draw.rect(surface, _GRID_OUTLINE, rect, width=1)
                    if symbol in "SCGE":
                        label = self._tile_font.render(symbol, True, "#ffffff")
                        surface.blit(label, label.get_rect(center=rect.center))

        row, col = state.position
        center = (col * tile + tile // 2, row * tile + tile // 2)
        pygame.draw.circle(surface, _AGENT, center, max(1, tile // 3))

        label, tint = self._status(state, outcome)
        y = self._board_height
        surface.fill(tint, pygame.Rect(0, y, self.size[0], _STATUS_HEIGHT))
        text = self._status_font.render(label, True, "#ffffff")
        surface.blit(text, text.get_rect(midleft=(14, y + (13 if detail else _STATUS_HEIGHT // 2))))
        if detail:
            subtext = self._detail_font.render(detail, True, "#ecf3f9")
            available = self.size[0] - 28
            if subtext.get_width() > available:
                subtext = pygame.transform.smoothscale(subtext, (available, subtext.get_height()))
            surface.blit(subtext, subtext.get_rect(midleft=(14, y + 32)))

    @staticmethod
    def _status(state: State, outcome: StepResult | None) -> tuple[str, str]:
        if outcome and outcome.terminated:
            return ("Escaped!", "#24563c") if outcome.success else ("Caught by a ghost", "#643550")
        if outcome and outcome.truncated:
            return "Time limit reached", "#684b2d"
        if state.collected_mask:
            return "Key collected - exit unlocked", "#244658"
        return "Find the key", "#26344b"


def draw_demo_frame(
    renderer: GameRenderer, surface: "Surface", session: DemoSession, label: str, *, paused: bool = False,
) -> None:
    mode = f"{label} (paused)" if paused else label
    detail = f"{mode} | Moves {session.steps} | Return {session.total_reward:+g}"
    renderer.draw(surface, session.state, outcome=session.outcome, detail=detail)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m haunted.rendering", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.json"))
    parser.add_argument("--agent", choices=AGENT_LABELS, default="manual")
    parser.add_argument("--policy", type=Path, help="saved JSON policy for the selected agent")
    parser.add_argument("--seed", type=int, help="episode seed (default: the first pilot seed)")
    parser.add_argument("--step-ms", type=int, default=220, help="milliseconds between replay moves")
    args = parser.parse_args()
    if args.policy is not None and args.agent == "manual":
        parser.error("--policy requires a trained --agent")
    if args.step_ms < 1:
        parser.error("--step-ms must be positive")
    try:
        config = load_config(args.config)
        policy = None if args.agent == "manual" else load_replay_policy(args.agent, args.policy)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"Unable to load the game or policy: {error}")
    try:
        import pygame
    except ImportError:
        parser.exit(1, "Install the preview dependency with pip install -r requirements.txt\n")

    pygame.display.init()
    pygame.font.init()
    try:
        grid = config.grid
        width, height = len(grid.rows[0]), len(grid.rows)
        tile = max(1, min(64, 900 // width, 660 // height))
        renderer = GameRenderer(grid, tile)
        screen = pygame.display.set_mode(renderer.size)
        label = AGENT_LABELS[args.agent]
        controls = "Arrows/WASD to move" if policy is None else "Space to pause/resume"
        pygame.display.set_caption(f"Haunted House Escape | {label} | {controls} | R reset | Esc quit")
        seed = config.evaluation.pilot_seeds[0] if args.seed is None else args.seed
        session = DemoSession(HauntedHouseEnv(config), seed, policy)
        movement = {
            pygame.K_UP: Action.UP, pygame.K_w: Action.UP,
            pygame.K_RIGHT: Action.RIGHT, pygame.K_d: Action.RIGHT,
            pygame.K_DOWN: Action.DOWN, pygame.K_s: Action.DOWN,
            pygame.K_LEFT: Action.LEFT, pygame.K_a: Action.LEFT,
        }
        replay_tick = None
        paused = False
        if policy is not None:
            replay_tick = pygame.event.custom_type()
            pygame.time.set_timer(replay_tick, args.step_ms)

        draw_demo_frame(renderer, screen, session, label)
        pygame.display.flip()
        while True:
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key == pygame.K_r:
                    session.reset()
                    paused = False
                elif policy is None and event.key in movement:
                    if not session.advance(movement[event.key]):
                        continue
                elif policy is not None and event.key == pygame.K_SPACE and not session.finished:
                    paused = not paused
                else:
                    continue
            elif event.type == replay_tick and not paused:
                try:
                    if not session.advance():
                        continue
                except KeyError as error:
                    parser.exit(1, f"Policy has no action for {error}. Check the policy and map.\n")
            elif event.type != pygame.WINDOWEXPOSED:
                continue
            draw_demo_frame(renderer, screen, session, label, paused=paused)
            pygame.display.flip()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
