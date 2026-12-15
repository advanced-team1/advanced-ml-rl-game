# Phase 3 evaluation protocol (Member 5)

This document describes the Phase 3 harness and the settings for reproducing the [official held-out comparison](../experiments/results/final/results.md).

## What was added

| File | Purpose |
| --- | --- |
| `src/haunted/comparison.py` | Seed release, repeated training, freeze check, evaluation, summary, tables. |
| `src/haunted/plots.py` | SVG charts using only the standard library. |
| `experiments/plan.json` | Hyperparameters, budgets and the REINFORCE action rule. Members 3 and 4 edit it while tuning. |
| `experiments/reinforce_pilot_sweep.py` | Pilot-seed diagnostic for REINFORCE (see findings). |
| `tests/test_comparison.py` | 28 checks on seeds, statistics, records, tables, figures and the freeze. |

## Run order

From the repository root. Replace `pilot` with `final` for the final run.

```text
$env:PYTHONPATH = (Resolve-Path .\src).Path
& .\.venv\Scripts\python.exe -B -m haunted.comparison train --phase pilot
& .\.venv\Scripts\python.exe -B -m haunted.comparison evaluate --phase pilot
& .\.venv\Scripts\python.exe -B -m haunted.comparison report --phase pilot
```

To reproduce the adopted comparison, train and freeze the three methods under the adopted plan. Pass the archived release of seeds 301–330 to evaluation. The output path keeps the published evidence available.

```powershell
$plan = 'experiments/plan_reinforce_success.json'
$runs = 'experiments/runs/release-check'
$seeds = 'experiments/results/final/final_seeds.json'
& .\.venv\Scripts\python.exe -B -m haunted.comparison --plan $plan --runs $runs train --phase final
& .\.venv\Scripts\python.exe -B -m haunted.comparison --plan $plan --runs $runs evaluate --phase final --seeds $seeds
& .\.venv\Scripts\python.exe -B -m haunted.comparison --plan $plan --runs $runs report --phase final --out experiments/local/release-check
```

Run all stages of one phase on the same machine with nothing else running, because the protocol compares training times.

## What is frozen, and how it is enforced

The `train` stage trains every run, saves each policy, and writes `experiments/runs/<phase>-freeze.json` with the SHA-256 of the config file, the map, the plan and every policy file. The `evaluate` stage recomputes those digests first. If the config, the map, any hyperparameter, any action rule or any policy changed, it stops and names what changed. Training will not overwrite a freeze unless `--force` is given.

The final seed list is released once by `seeds` (default 301 to 330). The command checks that it has the configured count, no duplicates and no overlap with the training or pilot seeds, then stores a digest. `evaluate` rejects an edited list, and every final record stores the list's digest. The seed list is not read during training.

## Settings in the adopted plan

| Choice | Setting | Why |
| --- | --- | --- |
| Independent runs | 3 for Q-learning and REINFORCE, with run seeds 101, 102, 103 | The base config proposes three independent training runs. |
| Value Iteration repeats | 3 solves of the same model | The method is deterministic, so the repeats give timing only. The record states this. |
| Training budget | Q-learning 3,000 episodes, REINFORCE 4,000 episodes | REINFORCE uses 2,000 success-only episodes followed by 2,000 with the original rewards. Evaluation uses the original rewards for each method. |
| Action rule at evaluation | Value Iteration: table lookup. Q-learning: greedy. REINFORCE: sampled from the softmax | This follows the example in `experiments/README.md`. `"greedy"` is also supported for REINFORCE. |
| Variability statistic | Sample standard deviation (n-1) of the per-run metric, plus the range | With 3 runs the SD is a rough estimate. The tables also show the range. |
| Timer boundary | Value Iteration: sweeps only, model build separate. Q-learning and REINFORCE: the training episode loop | Each record states its boundary. |

## Findings from the pilot rehearsal

The rehearsal used the pilot seeds (201 to 203). The generated report records the machine used for its timing measurements.

1. **Value Iteration and Q-learning solve the game.** All three solves of Value Iteration gave one identical policy with return 116. All three Q-learning runs gave return 116 in 14 steps, from three different policies.
2. **The original REINFORCE baseline did not solve the pilot.** All three runs scored 0% success on the pilot seeds, matching Member 4's own result (mean return -77, 0%). Its training curve is still rising at episode 2000.
3. **More training or a larger learning rate does not fix it.** `experiments/reinforce_pilot_sweep.py` tries learning rates 0.001 to 1.0 at 2000 and 10,000 episodes. No run succeeded on any pilot episode. At rates 0.01 and 0.1 the policies settle on returns of -7 or -37, which are the two cheapest ways to die to a ghost (with the key, and without it). At 0.5 and above they time out.
4. **Likely cause.** A uniformly random policy reaches the exit in about 0.9% of episodes, so the +100 reward is rare early on. Meanwhile, dying to a ghost with the key (-7) scores better than wandering until the step cap (best -50). This is the ordering noted in `docs/phase1_validation.md`. A policy that explores little ends at the ghost. The [REINFORCE investigation](reinforce_diagnosis.md) documents the later training fix and the held-out result.

## Other issues found

| Issue | Evidence | Suggested owner |
| --- | --- | --- |
| Held-out seeds add no variation for greedy policies. | The environment never uses its RNG (`test_outcomes_do_not_depend_on_the_seed`), and every Q-learning evaluation episode was identical. | Report text |

The shared comparison and REINFORCE pilot diagnostic now cycle through the configured training seeds. The run seed controls each learner's action RNG. The README uses pytest for all tests, and `requirements.txt` declares pytest and matplotlib so the suite and PNG exports can run on a clean setup.

## Limits to state in the report

- The game and the policies are deterministic or nearly so. Thirty held-out episodes mostly repeat each other, so the variability that matters is across training runs, and three runs is a small sample.
- Training time covers one machine and one process. Value Iteration times are a few milliseconds, so they are noisy.
- Training returns include exploration, so they are not comparable with evaluation returns.

## Outputs

`report` writes to `experiments/results/<phase>/`: `results.md` (three tables and a variability note), `comparison_table.csv`, `series_summary.json` (run IDs, counts, statistics and plot inputs), and six SVG figures: `returns`, `success_rate`, `training_time`, and one convergence plot per method. The convergence plots keep sweeps and episodes on separate axes. Every table cites its run IDs.
