# Architecture

## Entry points and shared interfaces

| Area | File | Contract |
| --- | --- | --- |
| Config and map | `config.py`, `configs/base.json`, `assets/maps/` | A validated board with a map ID and SHA-256, reward settings, episode limit, and training and pilot seeds. |
| Environment | `environment.py` | Construct `HauntedHouseEnv(config)`, then use `reset(seed=...) -> State` and `step(action) -> StepResult`. A result carries the next state, reward, terminal status, time-limit status, and success. |
| Planning model | `planner.py` | `states()` enumerates states. `transitions(state, action)` returns the finite distribution of game outcomes for an action. |
| Policies | `agents/__init__.py` | `policy(state, rng) -> Action`. Greedy and stochastic policies use the same evaluation interface. |
| Agent training | `agents/` and `training.py` | Each method owns its training signature and returns a policy, a named convergence series, and elapsed training seconds. |
| Evaluation | `evaluation.py` | `evaluate(env, policy, seeds=..., max_steps=...)` runs a frozen policy and returns episode records, mean total return, and success rate. |
| Preview and demo | `rendering.py` | The separate Pygame command supports keyboard play and saved-policy replay. `demo.py` drives the headless environment and tracks moves and return. `GameRenderer.draw(...)` displays its state and episode outcome. |

Python modules are under `src/haunted/`. Headless checks use `python -m haunted check`. The playable demo uses `python -m haunted.rendering`. See the [controls and evidence](phase4_demo.md).

## Environment and planner agreement

`HauntedHouseEnv.resolve_action(state, action)` supplies the deterministic next state, reward, and terminal flags. The simulator calls it before applying the action limit. For the planner handoff, wrap each active state's result in a single `Transition` with probability 1. Ghost cells and the unlocked exit are terminal states with zero continuation value and no outgoing decisions.

The episode limit is an external rollout cap. `step()` reports success or ghost failure as termination, and an otherwise unfinished episode at the cap as truncation. A terminal outcome on the last permitted action takes precedence. Reset before taking a step after either condition. Value Iteration plans the discounted game without a countdown state. The team should record the resulting planning/evaluation horizon difference. If time becomes part of the task itself, add it to `State` and to both model and simulator rules before training.

The [planner tests](../tests/test_planner.py) verify agreement between the model and simulator for every state and action on manor-v1 and for seeded rollouts. The separate robustness evaluator applies stochastic actions only at test time.

## Training and evaluation flow

1. Load a committed configuration and map. Each trainer produces a policy and method-specific convergence series.
2. Use training seeds for rollouts and pilot seeds for tuning. Freeze the code, config, policies, hyperparameters and action-selection rule before releasing the shared final seeds.
3. Evaluate frozen policies with fresh seeded resets and a separate policy RNG. Use the same final seed list, episode cap, rewards, and start rules for every method. The evaluator requires the environment to signal termination or truncation by the cap.
4. Write run records for trained policies, metrics and convergence. Record planner sweeps and Bellman residuals for Value Iteration, and episode returns for Q-learning and REINFORCE. See [the experiment protocol](../experiments/README.md).
