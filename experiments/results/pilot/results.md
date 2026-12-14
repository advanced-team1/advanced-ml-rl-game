# Comparison results (pilot)

> **Pilot rehearsal.** These numbers check the pipeline and support tuning. They are not the final comparison.

Code revision `f4610e96bfb8`, map `manor-v1` (SHA-256 `fb21dbe2c476`), 3 evaluation episodes per run on seeds 201 to 203 (the configured pilot seeds).
Machine: Windows-11-10.0.26300-SP0; Intel64 Family 6 Model 186 Stepping 2, GenuineIntel.

## Table 1. Return and success on shared evaluation episodes

| Method | Runs | Episodes per run | Mean return (mean ± SD across runs) | Run range | Success rate (mean ± SD) | Mean steps | Record IDs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | 3 | 3 | 116.00 ± 0.00 | 116.00 to 116.00 | 100.0% ± 0.0% | 14.0 ± 0.0 | pilot-value_iteration-r1, pilot-value_iteration-r2, pilot-value_iteration-r3 |
| Q-learning | 3 | 3 | 116.00 ± 0.00 | 116.00 to 116.00 | 100.0% ± 0.0% | 14.0 ± 0.0 | pilot-q_learning-r1, pilot-q_learning-r2, pilot-q_learning-r3 |
| REINFORCE | 3 | 3 | -90.33 ± 1.73 | -92.33 to -89.33 | 0.0% ± 0.0% | 19.2 ± 0.2 | pilot-reinforce-r1, pilot-reinforce-r2, pilot-reinforce-r3 |

SD is the sample standard deviation of the per-run metric across independent runs. Mean return is the undiscounted reward sum per episode.

## Table 2. Training cost

| Method | Budget | Training or solve seconds | Model build seconds | End-to-end seconds |
| --- | --- | --- | --- | --- |
| Value Iteration | 3 solves, 50 states, 23 sweeps | 0.0099 ± 0.0025 | 0.0081 ± 0.0022 | 0.0180 ± 0.0047 |
| Q-learning | 3000 training episodes per run | 0.3534 ± 0.0195 | n/a | 0.3534 ± 0.0195 |
| REINFORCE | 2000 training episodes per run | 1.0844 ± 0.0124 | n/a | 1.0844 ± 0.0124 |

Timer boundaries: Value Iteration: training_seconds is the Bellman sweeps only. model_build_seconds is planner and transition-table construction. Both come from value_iteration(). Q-learning: training_seconds is the episode loop in train_q_learning() (env stepping included). REINFORCE: training_seconds is the episode loop in reinforce.train() (env stepping included).

## Table 3. How episodes ended and how actions were chosen

| Method | Distinct policies | Ghost endings | Timeouts | Evaluation action rule |
| --- | --- | --- | --- | --- |
| Value Iteration | 1 of 3 | 0 | 0 | greedy table lookup; ties to the first action in UP, RIGHT, DOWN, LEFT order |
| Q-learning | 3 of 3 | 0 | 0 | greedy over the Q-table; ties broken with the policy RNG |
| REINFORCE | 3 of 3 | 9 | 0 | sampled from the softmax action probabilities |

## Leaders by metric

- **Mean return** — Value Iteration, Q-learning (116.00).
- **Success rate** — Value Iteration, Q-learning (100.0%).
- **End-to-end training cost** — Value Iteration (0.0180 s).

End-to-end time includes Value Iteration model construction. The methods use different training budgets, so these timings describe this experiment.

## Reading the variability

- Value Iteration is deterministic: 3 solves produced one identical policy, so return and success do not vary across runs and the repeats only supply timing variability.
- Q-learning: every evaluation episode in every run was identical, so the evaluation seeds add no variation. Variability comes from the independent training runs.

## Figures

- `returns.svg`: mean return per method, whiskers show SD across runs, dots show single runs.
- `success_rate.svg`: success rate per method with the same whiskers and dots.
- `training_time.svg`: training or solve time and Value Iteration model build time (log scale).
- `convergence_value_iteration.svg`: Bellman residual by sweep (x axis is sweeps).
- `convergence_q_learning.svg`, `convergence_reinforce.svg`: training episode return, 50-episode moving average (x axis is training episodes).
