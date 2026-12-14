"""Pygame preview and frame rendering for the headless Haunted House game."""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from .config import GridMap, load_config
from .environment import HauntedHouseEnv, State, StepResult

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

    @property
    def size(self) -> tuple[int, int]:
        return max(260, self._board_width), self._board_height + _STATUS_HEIGHT

    def draw(self, surface: "Surface", state: State, *, outcome: StepResult | None = None) -> None:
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
        surface.blit(text, text.get_rect(midleft=(14, y + _STATUS_HEIGHT // 2)))

    @staticmethod
    def _status(state: State, outcome: StepResult | None) -> tuple[str, str]:
        if outcome and outcome.terminated:
            return ("Escaped!", "#24563c") if outcome.success else ("Caught by a ghost", "#643550")
        if outcome and outcome.truncated:
            return "Time limit reached", "#684b2d"
        if state.collected_mask:
            return "Key collected - exit unlocked", "#244658"
        return "Find the key", "#26344b"


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m haunted.rendering", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.json"))
    args = parser.parse_args()
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")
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
        pygame.display.set_caption(f"Haunted House Escape | {grid.map_id} | Esc to close")
        state = HauntedHouseEnv(config).reset(seed=config.evaluation.training_seeds[0])
        renderer.draw(screen, state)
        pygame.display.flip()
        while True:
            event = pygame.event.wait()
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                return
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
