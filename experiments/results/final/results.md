# Comparison results (final)

Code revision `0bdfa5344955`, map `manor-v1` (SHA-256 `fb21dbe2c476`), 30 evaluation episodes per run on seeds 301 to 330 (final list digest `9956f87fd84f`).
Machine: Windows-11-10.0.26300-SP0; AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD.

## Table 1. Return and success on shared evaluation episodes

| Method | Runs | Episodes per run | Mean return (mean ± SD across runs) | Run range | Success rate (mean ± SD) | Mean steps | Record IDs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | 3 | 30 | 116.00 ± 0.00 | 116.00 to 116.00 | 100.0% ± 0.0% | 14.0 ± 0.0 | final-value_iteration-r1, final-value_iteration-r2, final-value_iteration-r3 |
| Q-learning | 3 | 30 | 116.00 ± 0.00 | 116.00 to 116.00 | 100.0% ± 0.0% | 14.0 ± 0.0 | final-q_learning-r1, final-q_learning-r2, final-q_learning-r3 |
| REINFORCE | 3 | 30 | 110.24 ± 0.68 | 109.83 to 111.03 | 100.0% ± 0.0% | 15.3 ± 0.2 | final-reinforce-r1, final-reinforce-r2, final-reinforce-r3 |

SD is the sample standard deviation of the per-run metric across independent runs. Mean return is the undiscounted reward sum per episode.

## Table 2. Training cost

| Method | Budget | Training or solve seconds | Model build seconds | End-to-end seconds |
| --- | --- | --- | --- | --- |
| Value Iteration | 3 solves, 50 states, 23 sweeps | 0.0039 ± 0.0015 | 0.0025 ± 0.0006 | 0.0064 ± 0.0020 |
| Q-learning | 3000 training episodes per run | 0.5485 ± 0.0329 | n/a | 0.5485 ± 0.0329 |
| REINFORCE | 4000 episodes per run (2000 success-only, 2000 original rewards) | 3.2586 ± 0.2411 | n/a | 3.2586 ± 0.2411 |

Timer boundaries: Value Iteration: training_seconds is the Bellman sweeps only. model_build_seconds is planner and transition-table construction. Both come from value_iteration(). Q-learning: training_seconds is the episode loop in train_q_learning() (env stepping included). REINFORCE: training_seconds sums the two episode loops, including env stepping. The between-stage exact outcome checks are excluded.

## Table 3. How episodes ended and how actions were chosen

| Method | Distinct policies | Ghost endings | Timeouts | Evaluation action rule |
| --- | --- | --- | --- | --- |
| Value Iteration | 1 of 3 | 0 | 0 | greedy table lookup; ties to the first action in UP, RIGHT, DOWN, LEFT order |
| Q-learning | 3 of 3 | 0 | 0 | greedy over the Q-table; ties broken with the policy RNG |
| REINFORCE | 3 of 3 | 0 | 0 | sampled from the softmax action probabilities |

## Leaders by metric

- **Mean return** — Value Iteration, Q-learning (116.00).
- **Success rate** — Value Iteration, Q-learning, REINFORCE (100.0%).
- **End-to-end training cost** — Value Iteration (0.0064 s).

End-to-end time includes Value Iteration model construction. The methods use different training budgets, so these timings describe this experiment.

## Reading the variability

- Value Iteration is deterministic: 3 solves produced one identical policy, so return and success do not vary across runs and the repeats only supply timing variability.
- Q-learning: every evaluation episode in every run was identical, so the evaluation seeds add no variation. Variability comes from the independent training runs.

REINFORCE used a terminal success-only training signal during warm-up and the original game rewards during fine-tuning. The convergence plot uses the original game returns throughout. All evaluations use the original rewards.

## Figures

- `returns.svg`: mean return per method, whiskers show SD across runs, dots show single runs.
- `success_rate.svg`: success rate per method with the same whiskers and dots.
- `training_time.svg`: training or solve time and Value Iteration model build time (log scale).
- `convergence_value_iteration.svg`: Bellman residual by sweep (x axis is sweeps).
- `convergence_q_learning.svg`, `convergence_reinforce.svg`: training episode return, 50-episode moving average (x axis is training episodes).
