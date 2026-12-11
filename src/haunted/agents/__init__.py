"""Shared action-selection contract for learned and planned policies."""

from random import Random
from typing import Protocol

from ..environment import Action, State


class Policy(Protocol):
    def __call__(self, state: State, rng: Random, /) -> Action:
        """Choose an action with a supplied RNG for reproducible evaluation."""
        ...


from .q_learning import QLearningAgent

__all__ = ["Policy", "QLearningAgent"]