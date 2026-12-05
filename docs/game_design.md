# Haunted House Escape game design

The agent must collect the key and reach the exit while avoiding ghosts and spending as few actions as possible. Movement is deterministic.

## Manor grid

```text
#########
#S..#..E#
#.#.#.#.#
#.......#
#.###G#.#
#C..G...#
#########
```

`S` marks the agent's starting cell, `E` the locked exit, `#` a wall, `G` a ghost, `C` the collectible key, and `.` clear floor. The loader checks that the exit has a safe route from the start and that all keys are accessible without crossing the exit. [Map file](../assets/maps/manor_v1.txt)

A safe route goes down four times to the key, up twice to the middle corridor, right six times, and up twice to escape. It takes 14 actions and earns a total of +116.

## State and actions

| Element | Rule |
| --- | --- |
| State | Zero-based `(row, col)`, a collectible bit mask, and a hazard phase. Key bits are assigned in row-major order. |
| Initial conditions | Reset seeds the environment RNG and restores the fixed start at `S`, an empty key mask, hazard phase zero, and a fresh action budget. |
| Actions | Up, right, down, and left attempt one orthogonal move. Walls, grid boundaries, and the locked exit keep the agent in its current cell. |
| Key and exit | The first visit to a key cell sets its bit and awards the pickup bonus. Any collected key unlocks the exit. Entering the unlocked exit ends the episode in success. |
| Ghosts | Ghosts occupy fixed cells and the hazard phase is always zero. Entering a ghost cell ends the episode in failure. |
| Cap | The 80th action truncates a still-active episode. Success or ghost failure on that action takes precedence. The action count lives outside the planning state. |

## Rewards

Every action costs 1 point, including blocked and terminal actions. A move can also add one event reward.

| Event | Event reward | Total for the action |
| --- | ---: | ---: |
| Ordinary move or key revisit | 0 | -1 |
| Wall, boundary, or locked exit | -10 | -11 |
| First key pickup | +30 | +29 |
| Ghost collision | -30 | -31 |
| Enter unlocked exit | +100 | +99 |

The rewards and action limit are set in [base.json](../configs/base.json).

## Environment pseudocode

```text
reset(seed)
    seed the environment RNG
    initialize position = S, collected_mask = 0, hazard_phase = 0
    set step_count = 0 and episode_finished = false
    return state

resolve_action(state, action)
    find the destination for the cardinal move
    start reward at step_reward
    if a wall, boundary, or locked exit blocks movement
        keep the current state and add blocked_move reward
        return the outcome
    move to the destination
    if landing on a ghost, add hazard reward and mark terminal failure
    if landing on a new key, set its bit and add collectible reward
    if landing on the unlocked exit, add exit reward and mark terminal success
    return the outcome

step(action)
    require a reset episode that has not finished
    resolve_action on the current state
    increment step_count
    truncate if the limit is reached and the outcome is nonterminal
    update state and the finished flag
    return next state, reward, terminated, truncated, success
```
