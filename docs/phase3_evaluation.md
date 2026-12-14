# Phase 3 evaluation protocol (Member 5)

This document describes how the three methods are compared and what the Phase 3 harness checks. It holds no final results. The tables and figures come from run records, and `results.md` is generated from them.

## What was added

| File | Purpose |
| --- | --- |
| `src/haunted/comparison.py` | Seed release, repeated training, freeze check, evaluation, summary, tables. |
| `src/haunted/plots.py` | SVG charts using only the standard library. |
| `experiments/plan.json` | Hyperparameters, budgets and the REINFORCE action rule. Members 3 and 4 edit it while tuning. |
| `experiments/reinforce_pilot_sweep.py` | Pilot-seed diagnostic for REINFORCE (see findings). |
| `tests/test_comparison.py` | 28 checks on seeds, statistics, records, tables, figures and the freeze. |

No existing file was changed.

## Run order

From the repository root. Replace `pilot` with `final` for the final run.

```text
$env:PYTHONPATH = (Resolve-Path .\src).Path
& .\.venv\Scripts\python.exe -B -m haunted.comparison train --phase pilot
& .\.venv\Scripts\python.exe -B -m haunted.comparison evaluate --phase pilot
& .\.venv\Scripts\python.exe -B -m haunted.comparison report --phase pilot
```

For the final run, release the seed list once, then pass it to the evaluate stage:

```text
& .\.venv\Scripts\python.exe -B -m haunted.comparison seeds
& .\.venv\Scripts\python.exe -B -m haunted.comparison train --phase final
& .\.venv\Scripts\python.exe -B -m haunted.comparison evaluate --phase final --seeds experiments\final_seeds.json
& .\.venv\Scripts\python.exe -B -m haunted.comparison report --phase final
```

Run all stages of one phase on the same machine with nothing else running, because the protocol compares training times.

## What is frozen, and how it is enforced

The `train` stage trains every run, saves each policy, and writes `experiments/runs/<phase>-freeze.json` with the SHA-256 of the config file, the map, the plan and every policy file. The `evaluate` stage recomputes those digests first. If the config, the map, any hyperparameter, any action rule or any policy changed, it stops and names what changed. Training will not overwrite a freeze unless `--force` is given.

The final seed list is released once by `seeds` (default 301 to 330). The command checks that it has the configured count, no duplicates and no overlap with the training or pilot seeds, then stores a digest. `evaluate` rejects an edited list, and every final record stores the list's digest. The seed list is not read during training.

## Protocol choices to confirm with Members 2 to 4

| Choice | Default in `plan.json` | Why |
| --- | --- | --- |
| Independent runs | 3 for Q-learning and REINFORCE, with run seeds 101, 102, 103 | The base config proposes three independent training runs. |
| Value Iteration repeats | 3 solves of the same model | The method is deterministic, so the repeats give timing only. The record states this. |
| Training budget | Q-learning 3000 episodes, REINFORCE 2000 | These match the budgets in the Phase 2 artifacts. They are not equal, so change `plan.json` if the team wants equal budgets. |
| Action rule at evaluation | Value Iteration: table lookup. Q-learning: greedy. REINFORCE: sampled from the softmax | This follows the example in `experiments/README.md`. `"greedy"` is also supported for REINFORCE. |
| Variability statistic | Sample standard deviation (n-1) of the per-run metric, plus the range | With 3 runs the SD is a rough estimate. The tables also show the range. |
| Timer boundary | Value Iteration: sweeps only, model build separate. Q-learning and REINFORCE: the training episode loop | Each record states its boundary. |

## Findings from the pilot rehearsal

The rehearsal used the pilot seeds (201 to 203) and a Linux sandbox, so its timings are not the team's. Re-run on the team machine before quoting any time.

1. **Value Iteration and Q-learning solve the game.** All three solves of Value Iteration gave one identical policy with return 116. All three Q-learning runs gave return 116 in 14 steps, from three different policies.
2. **REINFORCE does not solve it with the current settings.** All three runs scored 0% success on the pilot seeds, matching Member 4's own result (mean return -77, 0%). Its training curve is still rising at episode 2000.
3. **More training or a larger learning rate does not fix it.** `experiments/reinforce_pilot_sweep.py` tries learning rates 0.001 to 1.0 at 2000 and 10,000 episodes. No run succeeded on any pilot episode. At rates 0.01 and 0.1 the policies settle on returns of -7 or -37, which are the two cheapest ways to die to a ghost (with the key, and without it). At 0.5 and above they time out.
4. **Likely cause.** A uniformly random policy reaches the exit in about 0.9% of episodes, so the +100 reward is rare early on. Meanwhile, dying to a ghost with the key (-7) scores better than wandering until the step cap (best -50). This is the ordering noted in `docs/phase1_validation.md`. A policy that explores little ends at the ghost. Options for Member 4 to test on the pilot seeds, none of which I have tried: an entropy bonus, a longer exploration phase, or reporting REINFORCE as it is.

## Other issues found

| Issue | Evidence | Suggested owner |
| --- | --- | --- |
| `tests/test_reinforce.py` imports `pytest`, which is not in `requirements.txt`. | The README's `unittest discover` command fails with `ModuleNotFoundError` in a fresh environment. With pytest installed, `unittest` still does not run its plain test functions. | Member 4, or Member 6 |
| `reinforce.train` and `q_learning.train` reset the environment with `seed + episode`, so training seeds span the pilot and final values. | For seed 101 and 2000 episodes the seeds run from 102 to 2101. | Members 3 and 4 |
| Held-out seeds add no variation for greedy policies. | The environment never uses its RNG (`test_outcomes_do_not_depend_on_the_seed`), and every Q-learning evaluation episode was identical. | Report text |
| `experiments/README.md` says no measurements exist yet. | Quoted from the file. | Member 5, after the final run |

The seed issue has no effect today because the environment ignores its seed. It would break the disjoint-seed rule if randomness is added. The harness avoids it for Q-learning by using `training.train_q_learning`, which cycles through the configured training seeds, but REINFORCE still uses the offset.

## Limits to state in the report

- The game and the policies are deterministic or nearly so. Thirty held-out episodes mostly repeat each other, so the variability that matters is across training runs, and three runs is a small sample.
- Training time covers one machine and one process. Value Iteration times are a few milliseconds, so they are noisy.
- Training returns include exploration, so they are not comparable with evaluation returns.

## Outputs

`report` writes to `experiments/results/<phase>/`: `results.md` (three tables and a variability note), `comparison_table.csv`, `series_summary.json` (run IDs, counts, statistics and plot inputs), and six SVG figures: `returns`, `success_rate`, `training_time`, and one convergence plot per method. The convergence plots keep sweeps and episodes on separate axes. Every table cites its run IDs.
