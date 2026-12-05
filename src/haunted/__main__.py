"""Command-line checks that can run without a display or Pygame."""

import argparse
from pathlib import Path

from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m haunted", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="validate the config, seed split and map")
    check.add_argument("--config", type=Path, default=Path("configs/base.json"))
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")
    grid = config.grid
    print(f"Config OK: {args.config}")
    print(f"Map: {grid.map_id} ({len(grid.rows[0])} x {len(grid.rows)})")
    print(f"Map SHA-256: {grid.digest}")
    print(f"Episode step limit: {config.max_steps}")
    print(
        f"Seeds: {len(config.evaluation.training_seeds)} training, "
        f"{len(config.evaluation.pilot_seeds)} pilot; "
        f"{config.evaluation.final_episode_count} final episodes planned"
    )


if __name__ == "__main__":
    main()
