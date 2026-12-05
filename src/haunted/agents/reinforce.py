"""Tabular REINFORCE implementation belongs to Member 4."""

from ..environment import Environment
from ..training import TrainingResult


def train(env: Environment, *, seed: int, episodes: int) -> TrainingResult:
    """Learn a stochastic policy from trajectories and record episode returns."""
    raise NotImplementedError("Member 4: implement tabular REINFORCE and policy sampling")
