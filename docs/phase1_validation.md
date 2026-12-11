# Phase 1 validation (Member 5)

Scope: review the reward configuration, validate the map routes, and smoke-test successful, failed and truncated episodes. The checks are in `tests/test_phase1_validation.py`. They only read the shared game and change no environment code.

Run from the repository root with `PYTHONPATH` set to `src`:

```text
python -B -m unittest tests.test_phase1_validation -v
```

## Result

All 21 checks pass on `configs/base.json` (map `manor-v1`) together with the existing environment and config tests.

| Area | What is checked | Outcome |
| --- | --- | --- |
| Reward review | Signs, ordering, and per-action totals match the design table (-1, -11, +29, -31, +99). A collected key cannot be farmed. | Pass |
| Reward review | A search over the shared rules finds the best possible return is 116, the same as the documented 14-action route. | Pass |
| Map routes | The shortest safe route is 14 actions and equals the documented route. | Pass |
| Map routes | The exit cannot be reached without the key. The key is reachable. Both ghosts can be entered. No floor cell is sealed off. | Pass |
| Map routes | The grid in `game_design.md` matches the map file. | Pass |
| Episodes | Success (116 in 14 actions), ghost failure (both ghosts), and truncation at the 80-action cap each end with the right flags and need a reset afterwards. | Pass |
| Episodes | Success or a ghost on the 80th action takes priority over truncation. Reset after any ending gives a clean episode. | Pass |
| Episodes | 300 random episodes always end within the cap, with consistent flags, rewards from the allowed set, and no success without the key. | Pass |

## Notes for the team

These are observations, not defects.

1. **Best return per ending.** Success 116, ghost failure -7 (collect the key, then enter the ghost at row 5, column 4), timeout -50 (collect the key, then keep moving until the cap). Timing out at the cap can score -880 with repeated blocked moves. A ghost collision is therefore a better result than timing out, which is worth explaining when learning curves are compared.
2. **Seeds do not change the game.** Movement is deterministic and the start is fixed, so every seed gives the same episode for a fixed route. Held-out seeds only change the outcome of stochastic policies. Value Iteration's policy gives identical episodes on every seed, so run-to-run variability has to come from repeated training runs. This matters for the Phase 3 evaluation design.
3. **Step cap.** The 80-action cap is about 5.7 times the 14-action best route, so truncation is reachable but does not interfere with good policies.
4. **Not covered.** Member 2's planner transitions, the agents, and `evaluation.py` are outside this check.
