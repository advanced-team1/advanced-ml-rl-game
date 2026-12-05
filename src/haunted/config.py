"""Load the experiment configuration and validate the authored grid."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

Position = tuple[int, int]

_TILES = frozenset("#.SCGE")
_REWARDS = ("step", "blocked_move", "collectible", "hazard", "exit")


class ConfigurationError(ValueError):
    """Invalid experiment settings or map data."""


@dataclass(frozen=True, slots=True)
class GridMap:
    map_id: str
    rows: tuple[str, ...]
    digest: str

    def positions(self, tile: str) -> tuple[Position, ...]:
        return tuple(
            (row, col)
            for row, line in enumerate(self.rows)
            for col, value in enumerate(line)
            if value == tile
        )


@dataclass(frozen=True, slots=True)
class Rewards:
    step: float
    blocked_move: float
    collectible: float
    hazard: float
    exit: float


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    training_seeds: tuple[int, ...]
    pilot_seeds: tuple[int, ...]
    final_episode_count: int


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    grid: GridMap
    rewards: Rewards
    max_steps: int
    evaluation: EvaluationSettings


def load_map(path: Path, map_id: str) -> GridMap:
    rows = tuple(path.read_text(encoding="utf-8").splitlines())
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ConfigurationError(f"{path}: map must be a nonempty rectangle")
    symbols = set("".join(rows))
    if unknown := symbols - _TILES:
        raise ConfigurationError(f"{path}: unknown tiles {sorted(unknown)!r}")
    if not symbols & {"#", "G"} or "C" not in symbols:
        raise ConfigurationError(f"{path}: include an obstacle and a collectible")

    digest = sha256("\n".join(rows).encode("utf-8")).hexdigest()
    grid = GridMap(map_id, rows, digest)
    starts, exits = grid.positions("S"), grid.positions("E")
    if len(starts) != 1 or len(exits) != 1:
        raise ConfigurationError(f"{path}: include exactly one start and one exit")

    reachable = _reachable_safe_cells(grid, starts[0])
    if exits[0] not in reachable:
        raise ConfigurationError(f"{path}: exit needs a route avoiding walls and hazards")
    if not set(grid.positions("C")) <= reachable:
        raise ConfigurationError(
            f"{path}: each collectible needs a safe route from the start without crossing the exit"
        )
    return grid


def _reachable_safe_cells(grid: GridMap, start: Position) -> set[Position]:
    reachable = {start}
    pending = [start]
    while pending:
        row, col = pending.pop()
        if grid.rows[row][col] == "E":
            continue
        for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            y, x = neighbor
            if (
                0 <= y < len(grid.rows)
                and 0 <= x < len(grid.rows[0])
                and grid.rows[y][x] not in "#G"
                and neighbor not in reachable
            ):
                reachable.add(neighbor)
                pending.append(neighbor)
    return reachable


def _object(value: object, label: str, keys: set[str]) -> dict:
    if not isinstance(value, dict) or value.keys() != keys:
        raise ConfigurationError(f"{label} must contain exactly: {', '.join(sorted(keys))}")
    return value


def _nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{label} must be a nonempty string")
    return value


def _positive_int(value: object, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ConfigurationError(f"{label} must be a positive integer")
    return value


def _finite_number(value: object, label: str) -> float:
    try:
        if type(value) in (int, float) and isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ConfigurationError(f"{label} must be a finite number")


def _seed_list(value: object, label: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value or any(type(seed) is not int for seed in value):
        raise ConfigurationError(f"{label} must be a nonempty list of integer seeds")
    if len(set(value)) != len(value):
        raise ConfigurationError(f"{label} must contain unique seeds")
    return tuple(value)


def load_config(path: str | Path) -> ProjectConfig:
    """Resolve the map path relative to the config file."""
    config_path = Path(path)
    data = _object(
        json.loads(config_path.read_text(encoding="utf-8")),
        "config",
        {"map", "rewards", "max_steps", "evaluation"},
    )
    map_data = _object(data["map"], "map", {"id", "path"})
    map_id = _nonempty_string(map_data["id"], "map.id")
    map_path = config_path.parent / _nonempty_string(map_data["path"], "map.path")
    reward_data = _object(data["rewards"], "rewards", set(_REWARDS))
    rewards = Rewards(
        **{name: _finite_number(reward_data[name], f"rewards.{name}") for name in _REWARDS}
    )
    max_steps = _positive_int(data["max_steps"], "max_steps")

    eval_data = _object(
        data["evaluation"],
        "evaluation",
        {"training_seeds", "pilot_seeds", "final_episode_count"},
    )
    training = _seed_list(eval_data["training_seeds"], "evaluation.training_seeds")
    pilot = _seed_list(eval_data["pilot_seeds"], "evaluation.pilot_seeds")
    if set(training) & set(pilot):
        raise ConfigurationError("training and pilot seeds must be disjoint")
    final_count = _positive_int(eval_data["final_episode_count"], "evaluation.final_episode_count")
    return ProjectConfig(
        load_map(map_path, map_id),
        rewards,
        max_steps,
        EvaluationSettings(training, pilot, final_count),
    )
