# Haunted House Escape game design draft

The agent explores a haunted house, collects valuables for positive reward, avoids ghosts and walls, and seeks a high-reward exit. The draft is a deterministic four-direction gridworld.

## Draft map

```text
#########
#S..#..E#
#.#.#.#.#
#..C....#
#.###G#.#
#C......#
#########
```

`S` is the start, `E` the exit, `#` a wall, `G` a ghost hazard, `C` a collectible, and `.` clear floor. The checked-in map is [manor_v1.txt](../assets/maps/manor_v1.txt). The loader verifies that the exit and every collectible have a route from the start that avoids walls and hazards.

## State and actions

| Element | Draft rule |
| --- | --- |
| State | Zero-based row and column, a collectible bit mask, and a hazard phase. Collectibles get stable bits in row-major order. The mask is initially zero. |
| Hazards | Ghosts are fixed in the draft and the hazard phase is always zero. Moving ghosts need enough phase or position information in the state to determine the next-outcome distribution. |
| Actions | Up, right, down, and left move one orthogonal cell. A wall or out-of-bounds attempt keeps the same position. |
| Goal | Entering the exit succeeds. Collectibles reward exploration and are optional in the draft. |
| Failure and cap | Entering a ghost tile terminates with failure. An otherwise running episode truncates at the configured step limit. |
| Initial conditions | Begin at `S` with all collectibles available and the hazard phase reset. Use the supplied seed for any future random reset or transition choices. |

## Draft rewards

Start each action with the step reward. Add a blocked-move event when appropriate, or apply the event for landing on a ghost, an uncollected item, or the exit. The map uses one symbol per tile.

| Event | Draft value |
| --- | ---: |
| Step | -0.05 |
| Blocked move | -0.20 |
| First pickup of each collectible | +1.00 |
| Ghost collision | -5.00 |
| Reach exit | +10.00 |

The episode limit is 80 actions. Values live in [base.json](../configs/base.json) and can change during pilot testing.

## Proposed environment pseudocode

```text
reset(seed)
    seed the environment RNG
    initialize position = S, collected_mask = 0, hazard_phase = 0
    set step_count = 0 and episode_finished = false
    return state

game_outcomes(state, action)
    resolve the cardinal move, or stay if a wall or boundary blocks it
    start reward at step_reward
    if blocked, add blocked_move reward
    if landing on a ghost, add hazard reward and mark terminal failure
    if landing on a new collectible, set its bit and add collectible reward
    if landing on the exit, add exit reward and mark terminal success
    return the outcome distribution (one outcome with probability 1 in the draft)

step(action)
    require a reset episode that has not finished
    sample game_outcomes(state, action) with the environment RNG
    increment step_count
    truncate if the limit is reached and the outcome is nonterminal
    update state and the finished flag
    return next state, reward, terminated, truncated, success

planner_transitions(state, action)
    return the game_outcomes distribution for nonterminal states
```

## Decisions for team agreement

- Confirm the map layout, reward values, 80-action cap, and whether exit access requires collecting any or all items.
- Decide whether ghosts stay fixed and cause immediate failure. If ghosts move, agree on the update order, collision rule, and the state needed to model them.
- Decide whether the limit stays an external rollout cap or becomes an explicit finite-horizon game rule.
- Confirm whether the final evaluation uses the fixed start or a shared seeded start distribution and record that decision before tuning.
