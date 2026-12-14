
"""Deterministic transition model built from the shared game rules."""

from collections.abc import Iterable

from .environment import (
    Action,
    HauntedHouseEnv,
    State,
    Transition,
)


class HauntedHouseTransitionModel:
    """Enumerate game states and transitions using the real environment."""

    def __init__(self, env: HauntedHouseEnv) -> None:
        self.env = env
        self._walkable_positions = tuple(
            (row, col)
            for row, line in enumerate(env.config.grid.rows)
            for col, tile in enumerate(line)
            if tile != "#"
        )
        self._key_count = len(env.config.grid.positions("C"))

    def states(self) -> Iterable[State]:
        """Return all possible positions and collectible masks."""
        for position in self._walkable_positions:
            for mask in range(1 << self._key_count):
                yield State(position=position, collected_mask=mask)

    def transitions(
        self, state: State, action: Action
    ) -> tuple[Transition, ...]:
        """Return the deterministic outcome from the shared game rules."""
        row, col = state.position
        tile = self.env.config.grid.rows[row][col]

        # Terminal states have no outgoing transitions.
        if tile in ("G", "E"):
            return ()

        result = self.env.resolve_action(state, action)

        return (Transition(probability=1.0, result=result),)
