# Haunted House Escape: MDP Specification and Planner Transitions

Phase 1 deliverable (Member 2). Source of truth: `src/haunted/environment.py` and `configs/base.json` (map `manor-v1`). The planner in `src/haunted/planner.py` implements these rules and `tests/test_planner.py` checks it against `HauntedHouseEnv`.

## 1. MDP definition

| Part | Definition |
| --- | --- |
| State `s` | `(position, collected_mask, hazard_phase)`. `position = (row, col)`. `collected_mask` is a bitmask with one bit per collectible `C`. `hazard_phase` is always 0 because ghosts are static. |
| Actions `A` | `UP (-1,0)`, `RIGHT (0,1)`, `DOWN (1,0)`, `LEFT (0,-1)`. |
| Transition `P(s' \| s, a)` | Deterministic: each `(s, a)` has exactly one next state with probability 1. |
| Reward `R` | `step = -1` on every move, plus `blocked_move = -10`, `collectible = +30`, `hazard = -30`, or `exit = +100` when that event happens. |
| Start | Tile `S`, `collected_mask = 0`. |
| Terminal | Entering a ghost tile `G` (failure) or the exit `E` with a key (success). |
| Time limit | `max_steps = 80`. Reaching it without a terminal outcome is truncation. |

Map `manor-v1` is 7 x 9 with one start, one exit, one collectible and two ghosts.
Reachable planning states: **50** (23 with `collected_mask = 0`, 27 with `collected_mask = 1`), of which **5** are terminal.

## 2. Transition rules (applied in this order)

Let `(r', c')` be the position after moving, `tile` the map symbol there, and `has_key = collected_mask != 0`.

1. **Blocked.** If `(r', c')` is outside the grid, or `tile = '#'`, or `tile = 'E'` and not `has_key`: the agent stays in place and gets `step + blocked_move = -11`.
2. **Ghost.** If `tile = 'G'`: move there, reward `step + hazard = -31`, episode terminates (failure).
3. **Exit.** If `tile = 'E'` (key held): move there, reward `step + exit = +99`, episode terminates (success).
4. **Collectible.** If the tile holds an uncollected collectible: move there, set its bit in `collected_mask`, reward `step + collectible = +29`.
5. **Ordinary move.** Move there, reward `step = -1`.

## 3. Pseudocode

```
reset(seed):
    state <- (start_position, collected_mask = 0, hazard_phase = 0)
    step_count <- 0
    finished <- false
    return state

step(action):
    require not finished
    outcome <- resolve(state, action)
    step_count <- step_count + 1
    if step_count = max_steps and not outcome.terminated:
        outcome.truncated <- true
    state <- outcome.state
    finished <- outcome.terminated or outcome.truncated
    return outcome

resolve(state, action):                       # shared rules, no time limit
    (r, c) <- state.position + delta(action)
    if (r, c) outside grid:                   return (state, step + blocked_move)
    tile <- map[r][c]
    if tile = '#' or (tile = 'E' and state.collected_mask = 0):
                                              return (state, step + blocked_move)
    next <- state with position (r, c)
    if tile = 'G':                            return (next, step + hazard, terminated)
    if tile = 'E':                            return (next, step + exit, terminated, success)
    if (r, c) holds an uncollected collectible:
        next.collected_mask <- next.collected_mask OR bit(r, c)
                                              return (next, step + collectible)
    return (next, step)

planner.transitions(state, action):           # used by Value Iteration
    if state is terminal:                     return [(1.0, state, reward 0, terminated)]
    return [(1.0, resolve(state, action))]
```

## 4. Assumptions

- Ghosts are static, so the dynamics are deterministic and `hazard_phase` never changes.
- The exit opens when at least one collectible is held. This map has one collectible, so this means "the key".
- Walking into a wall or the border leaves the state unchanged and costs `-11`.
- Picking up a collectible happens when the agent steps onto its tile, so the state "on the collectible tile with mask 0" is never reached.

## 5. Time-limit (truncation) treatment

The step counter is not part of the state, so the planner and Value Iteration solve the game without the 80-step cap. This is valid here because the best route needs only 14 steps (return 116) and the cap is 80. Truncation is applied only when policies are run in `HauntedHouseEnv.step()` during training and evaluation. Terminal states are absorbing with reward 0 so Value Iteration values stay finite.
