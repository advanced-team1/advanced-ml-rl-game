"""Headless game and transition model contracts for Member 1."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from .config import Position


class Action(Enum):
    UP = (-1, 0)
    RIGHT = (0, 1)
    DOWN = (1, 0)
    LEFT = (0, -1)


@dataclass(frozen=True, slots=True)
class State:
    position: Position
    collected_mask: int = 0
    hazard_phase: int = 0


@dataclass(frozen=True, slots=True)
class StepResult:
    state: State
    reward: float
    terminated: bool = False
    truncated: bool = False
    success: bool = False


@dataclass(frozen=True, slots=True)
class Transition:
    probability: float
    result: StepResult


class Environment(Protocol):
    def reset(self, *, seed: int) -> State:
        """Start an episode with an explicit environment seed."""
        ...

    def step(self, action: Action) -> StepResult:
        """Apply an action. A terminal game outcome takes priority over a time limit."""
        ...


class TransitionModel(Protocol):
    def states(self) -> Iterable[State]:
        """Enumerate the planning state space, including terminal states."""
        ...

    def transitions(self, state: State, action: Action) -> tuple[Transition, ...]:
        """Return model outcomes from the shared rules, excluding time truncation."""
        ...
