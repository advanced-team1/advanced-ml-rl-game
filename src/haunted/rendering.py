"""Pygame map preview. Member 6 will add play and trained policy replay."""

import argparse
from pathlib import Path

from .config import load_config

_TILE_COLORS = {
    "#": "#26344b",
    ".": "#17212f",
    "S": "#388f81",
    "C": "#bc8e38",
    "G": "#744b91",
    "E": "#3a8f50",
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m haunted.rendering", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.json"))
    args = parser.parse_args()
    try:
        grid = load_config(args.config).grid
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")
    try:
        import pygame
    except ImportError:
        parser.exit(1, "Install the optional preview dependency: pip install -r requirements.txt\n")

    pygame.display.init()
    pygame.font.init()
    try:
        width, height = len(grid.rows[0]), len(grid.rows)
        tile = max(1, min(64, 900 // width, 660 // height))
        screen = pygame.display.set_mode((width * tile, height * tile))
        pygame.display.set_caption(f"Haunted House Escape | {grid.map_id} | Esc to close")
        font = pygame.font.Font(None, max(12, tile // 2))
        for row, line in enumerate(grid.rows):
            for col, symbol in enumerate(line):
                rect = pygame.Rect(col * tile, row * tile, tile, tile)
                pygame.draw.rect(screen, _TILE_COLORS[symbol], rect)
                if tile >= 12:
                    pygame.draw.rect(screen, "#101622", rect, width=1)
                    if symbol in "SCGE":
                        label = font.render(symbol, True, "#ffffff")
                        screen.blit(label, label.get_rect(center=rect.center))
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
