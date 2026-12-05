"""Tabular Q-learning implementation belongs to Member 3."""

from ..environment import Environment
from ..training import TrainingResult


def train(env: Environment, *, seed: int, episodes: int) -> TrainingResult:
    """Learn a Q-table from interaction and record episode returns."""
    raise NotImplementedError("Member 3: implement tabular Q-learning and exploration")
