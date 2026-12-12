"""Planner transition model for Value Iteration (Phase 1, Member 2).

Builds the explicit MDP of the haunted house from the project config.
The rules below are written from the game specification (see docs/mdp_spec.md)
and are checked against HauntedHouseEnv by tests/test_planner.py.

The planner implements the TransitionModel protocol from environment.py:
    states()                    -> every state the planner can reach
    transitions(state, action)  -> ((probability, StepResult), ...)

Time truncation (max_steps) is NOT modelled here, as the protocol requires.
"""

from dataclasses import replace

from .config import ProjectConfig
from .environment import Action, State, StepResult, Transition


class HauntedPlanner:
    """Deterministic transition model: every (state, action) has one outcome."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self._rows = config.grid.rows
        self._rewards = config.rewards
        # Same bit assignment as the environment: i-th collectible -> bit i.
        self._key_bits = {
            position: 1 << index
            for index, position in enumerate(config.grid.positions("C"))
        }
        self.initial_state = State(config.grid.positions("S")[0])
        self._states = self._enumerate_states()
        self.state_index = {state: i for i, state in enumerate(self._states)}

    # ---- TransitionModel protocol -------------------------------------------------

    def states(self) -> tuple[State, ...]:
        """All reachable states from the start, terminal states included."""
        return self._states

    def transitions(self, state: State, action: Action) -> tuple[Transition, ...]:
        if not isinstance(action, Action):
            raise ValueError("action must be an Action")
        if self.is_terminal(state):
            # Absorbing terminal state: stays put, reward 0, so values stay finite.
            return (
                Transition(
                    1.0,
                    StepResult(
                        state, 0.0, terminated=True, success=self.is_success(state)
                    ),
                ),
            )
        return (Transition(1.0, self._move(state, action)),)

    # ---- helpers for planners -----------------------------------------------------

    def is_terminal(self, state: State) -> bool:
        row, col = state.position
        return self._rows[row][col] in "GE"

    def is_success(self, state: State) -> bool:
        row, col = state.position
        return self._rows[row][col] == "E"

    # ---- game rules ---------------------------------------------------------------

    def _move(self, state: State, action: Action) -> StepResult:
        r = self._rewards
        row = state.position[0] + action.value[0]
        col = state.position[1] + action.value[1]

        # Rule 1: leaving the grid, hitting a wall, or entering the exit without a key
        # keeps the agent in place and costs step + blocked_move.
        blocked = StepResult(state, r.step + r.blocked_move)
        if not (0 <= row < len(self._rows) and 0 <= col < len(self._rows[0])):
            return blocked
        tile = self._rows[row][col]
        has_key = state.collected_mask != 0
        if tile == "#" or (tile == "E" and not has_key):
            return blocked

        moved = replace(state, position=(row, col))

        # Rule 2: a ghost ends the episode with a failure.
        if tile == "G":
            return StepResult(moved, r.step + r.hazard, terminated=True)

        # Rule 3: the exit (with a key) ends the episode with a success.
        if tile == "E":
            return StepResult(moved, r.step + r.exit, terminated=True, success=True)

        # Rule 4: stepping on a not-yet-collected collectible picks it up.
        bit = self._key_bits.get((row, col), 0)
        if bit and not state.collected_mask & bit:
            picked = replace(moved, collected_mask=state.collected_mask | bit)
            return StepResult(picked, r.step + r.collectible)

        # Rule 5: ordinary move.
        return StepResult(moved, r.step)

    def _enumerate_states(self) -> tuple[State, ...]:
        seen = {self.initial_state}
        pending = [self.initial_state]
        while pending:
            state = pending.pop()
            for action in Action:
                for transition in self.transitions(state, action):
                    nxt = transition.result.state
                    if nxt not in seen:
                        seen.add(nxt)
                        pending.append(nxt)
        return tuple(
            sorted(seen, key=lambda s: (s.position, s.collected_mask, s.hazard_phase))
        )
