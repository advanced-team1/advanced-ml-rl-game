# Experiment protocol and run records

## Seed split and comparison

Use training seeds for learning and pilot seeds for model and hyperparameter choices. Member 5 releases a shared final seed list after the code revision, map, reward config, hyperparameters, policies and evaluation action rules are fixed. Keep that list in `experiments/local/` through tuning. Validate that the list contains the configured number of distinct seeds and is disjoint from the training and pilot lists before final evaluation. The same final episode seeds and environment setup apply to each frozen policy.

The base config proposes three independent training runs and 30 evaluation episodes per trained policy. Value Iteration is deterministic under a fixed model, tolerance, and tie-break rule. Record its actual number of solves, and label repeat timings or identical evaluation trajectories appropriately. State how actions are chosen at evaluation time, for example greedy Q-table actions and sampled probabilities for the learned REINFORCE policy. Log model access, stop conditions, compute setup, episode counts, and budgets. Use the same frozen game and reward setup for all methods.

Mean episode return is the mean undiscounted reward sum. Success rate is the fraction of episodes reaching the exit. For repeated training runs, report the mean and sample standard deviation or range of the per-run metrics. Give the run count and episodes per run. Time the training or planning call on the same machine. Record Value Iteration model-building time separately and include it when comparing end-to-end planner cost.

## Run record format

Save a UTF-8 JSON file per training repeat at `experiments/runs/<run-id>/record.json`. Use paths relative to the run directory when referencing files alongside the record. Include code revision, Python version, machine/timing notes, and the map hash printed by `python -m haunted check`. Keep the fully resolved configuration and the selected hyperparameters with the record.

| Field | Contents |
| --- | --- |
| `schema_version`, `run_id`, `algorithm`, `phase` | Format version (start at `1`), unique run identifier, agent name, and `pilot` or `final`. |
| `git_commit`, `python_version`, `machine` | Code revision, interpreter version, hardware, and timing conditions. |
| `map`, `config`, `hyperparameters` | Map ID and SHA-256, config snapshot including reward values and episode cap, and algorithm-specific settings including evaluation action rule. |
| `repeat_index`, `repeat_count`, `training_seed` | Run index and number of independent trained policies in the series. A deterministic planner may use a null training seed. |
| `evaluation_seeds`, `evaluation_episodes` | Seeds actually used and the episode count for this policy. Include the freeze reference for final runs. |
| `mean_return`, `success_rate` | Mean undiscounted episode return and goal-reaching fraction from 0 to 1. |
| `training_seconds`, `model_build_seconds` | Measured solver/training time and separate model-build time where applicable. Document the timer boundary. |
| `convergence` | An object with `metric` and `points`. Each point has a one-based `index` and a `value`. Use `bellman_residual_by_sweep` for Value Iteration, or `episode_return` for Q-learning and REINFORCE. |
| `episode_records` | Rows, or a path to a local file containing rows, with episode seed, return, success, steps, termination, and truncation. |

For repeated runs, save a series summary with the run IDs, run and episode counts, mean and variability statistic for return, success and timing, and the plot inputs. Keep sweep and episode axes distinct. Cite the record IDs in exported comparison tables and figures. The [pilot report](results/pilot/results.md) contains the rehearsal measurements. The comparison report generates the metric leaders and tables from each phase's run records.
