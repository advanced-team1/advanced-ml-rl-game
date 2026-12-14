# Value Iteration: Method, Equations and Settings

Phase 2 deliverable (Member 2). Code: `src/haunted/agents/value_iteration.py`. Tests: `tests/test_value_iteration.py`.

## Method

Value Iteration solves the haunted-house MDP exactly using the planner transition model (`src/haunted/planner.py`, rules in `docs/mdp_spec.md`). It needs the full model, so it uses no environment interaction and no random seeds.

**Bellman optimality update** (applied to every state in each sweep, using the previous sweep's values):

```
V_{k+1}(s) = max_a  sum_{s'} P(s' | s, a) [ R(s, a, s') + gamma * V_k(s') ]
```

The game is deterministic, so the sum has a single term. Terminal states are absorbing with reward 0 and keep `V = 0`.

**Stopping rule** (Bellman residual):

```
residual_k = max_s | V_{k+1}(s) - V_k(s) |      stop when residual_k < theta
```

**Policy extraction** (greedy):

```
pi(s) = argmax_a  sum_{s'} P(s' | s, a) [ R(s, a, s') + gamma * V(s') ]
```

Ties go to the first action in the order UP, RIGHT, DOWN, LEFT.

## Hyperparameters

| Setting | Value | Note |
| --- | --- | --- |
| Discount `gamma` | 0.99 | Must equal the `gamma` used by Q-learning and REINFORCE for a fair comparison. |
| Threshold `theta` | 1e-8 | Stop when the Bellman residual is below this. |
| Maximum sweeps | 10,000 | Safety cap; the run raises an error if it is reached. |
| Update style | Synchronous | Each sweep reads only the previous sweep's values. |
| Seeds | None | Deterministic: no sampling. |

## Outputs (written to `artifacts/value_iteration/`)

- `policy.json`: the frozen policy, one action for each of the 50 states (with map id and digest).
- `training_log.json`: hyperparameters, number of sweeps, `residual_by_sweep`, `model_seconds`, `solve_seconds`, and the value of the start state.

Command:

```
python -m haunted.agents.value_iteration --config configs/base.json --gamma 0.99 --theta 1e-8 --out artifacts/value_iteration
```

## Results on `manor-v1` (verified by the tests)

- 50 planning states, 23 sweeps, final residual 0.
- Residual by sweep starts at 99.0 and shrinks to 0, so it can be plotted for Phase 3 (Bellman residual by sweep).
- `V(start) = 103.74` with `gamma = 0.99`. With `gamma = 1.0` it is exactly 116, the return of the best route (14 steps, key then exit).
- Running the frozen policy in `HauntedHouseEnv` succeeds on all training and pilot seeds with total reward 116.0.
- **Timing is reported in two parts**: `model_seconds` (building the planner and transition table) and `solve_seconds` (the sweeps). Both are a few milliseconds, but the exact values change from run to run, so copy them from your own `training_log.json` into the report.
