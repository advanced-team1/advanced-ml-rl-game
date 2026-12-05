"""Headless haunted-house game and shared agent interfaces."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum
from random import Random
from typing import Protocol

from .config import Position, ProjectConfig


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


class HauntedHouseEnv:
    """Run a deterministic gridworld episode using a validated project config."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self._initial_state = State(config.grid.positions("S")[0])
        self._key_bits = {
            position: 1 << index
            for index, position in enumerate(config.grid.positions("C"))
        }
        self._rng = Random()
        self._state: State | None = None
        self._step_count = 0
        self._finished = False

    def reset(self, *, seed: int) -> State:
        self._rng.seed(seed)
        self._state = self._initial_state
        self._step_count = 0
        self._finished = False
        return self._state

    def step(self, action: Action) -> StepResult:
        if self._state is None or self._finished:
            raise RuntimeError("Call reset before stepping the environment.")

        outcome = self.resolve_action(self._state, action)
        self._step_count += 1
        if self._step_count == self.config.max_steps and not outcome.terminated:
            outcome = replace(outcome, truncated=True)
        self._state = outcome.state
        self._finished = outcome.terminated or outcome.truncated
        return outcome

    def resolve_action(self, state: State, action: Action) -> StepResult:
        """Apply the shared game rules to an active state without the rollout cap."""
        if not isinstance(action, Action):
            raise ValueError("action must be an Action")

        rows = self.config.grid.rows
        rewards = self.config.rewards
        row, col = state.position
        delta_row, delta_col = action.value
        row += delta_row
        col += delta_col
        if not (0 <= row < len(rows) and 0 <= col < len(rows[0])):
            return StepResult(state, rewards.step + rewards.blocked_move)

        tile = rows[row][col]
        collected = state.collected_mask
        if tile == "#" or (tile == "E" and collected == 0):
            return StepResult(state, rewards.step + rewards.blocked_move)

        position = (row, col)
        next_state = replace(state, position=position)
        if tile == "G":
            return StepResult(next_state, rewards.step + rewards.hazard, terminated=True)
        if tile == "E":
            return StepResult(
                next_state, rewards.step + rewards.exit, terminated=True, success=True
            )

        key_bit = self._key_bits.get(position, 0)
        if key_bit and not collected & key_bit:
            next_state = replace(next_state, collected_mask=collected | key_bit)
            return StepResult(next_state, rewards.step + rewards.collectible)
        return StepResult(next_state, rewards.step)
