# Optional bonus: robustness under unseen conditions

This supplement evaluates frozen policies from the original manor-v1 game on three one-factor changes. Its data comes from a separate robustness protocol and does not replace the primary Phase 5 evaluation.

## 1. Freeze and experimental design

Q-learning and tabular REINFORCE trained with five independent action RNG seeds, 101–105. They kept their adopted training settings and used the original map, start and game dynamics. The planner produced five deterministic Value Iteration solutions under the same seed labels. The labels index repeat solves. The planner has no seed-sensitive update and all five solves produced the same policy.

The fifteen policies were hashed and sealed in the [freeze manifest](../experiments/results/robustness/freeze.json) before testing. Each run was evaluated for 100 episodes per condition with seeds 1301–1400. The same 80-step cap and goal-reaching definition were used everywhere. All policies were frozen for every condition. The test variants were used only for evaluation.

| Condition | Single factor changed |
| --- | --- |
| Original | Fixed start at S, deterministic actions, key bonus +30. |
| Varied starts | Uniformly sample an empty floor tile from (1,2), (3,1), (3,5), and (5,7), with an empty key mask. Coordinate pairs are zero-based (row, column). |
| Action slip | Start at S and execute a uniformly sampled perpendicular action with probability 0.20. |
| Reduced key reward | Start at S with deterministic actions. Reduce the one-time key bonus from +30 to +10. |

## 2. Results

Each row represents 500 rollouts. SD is the sample standard deviation of the five run means. Change columns compare each variant against the same method on the original environment.

| Condition | Method | Escapes | Return mean ± SD | Success mean ± SD | Return change | Success change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Value Iteration | 500/500 | +116.00 ± 0.00 | 100.0% ± 0.0 pp | +0.00 | +0.0 pp |
| Original | Q-learning | 500/500 | +116.00 ± 0.00 | 100.0% ± 0.0 pp | +0.00 | +0.0 pp |
| Original | REINFORCE | 500/500 | +109.41 ± 0.85 | 100.0% ± 0.0 pp | +0.00 | +0.0 pp |
| Varied starts | Value Iteration | 500/500 | +113.69 ± 0.00 | 100.0% ± 0.0 pp | -2.31 | +0.0 pp |
| Varied starts | Q-learning | 276/500 | -136.59 ± 165.17 | 55.2% ± 14.8 pp | -252.59 | -44.8 pp |
| Varied starts | REINFORCE | 270/500 | -22.65 ± 5.75 | 54.0% ± 3.4 pp | -132.06 | -46.0 pp |
| Action slip | Value Iteration | 500/500 | +84.32 ± 0.00 | 100.0% ± 0.0 pp | -31.68 | +0.0 pp |
| Action slip | Q-learning | 492/500 | +82.24 ± 3.31 | 98.4% ± 3.6 pp | -33.76 | -1.6 pp |
| Action slip | REINFORCE | 483/500 | +61.41 ± 1.42 | 96.6% ± 1.1 pp | -48.00 | -3.4 pp |
| Reduced key reward | Value Iteration | 500/500 | +96.00 ± 0.00 | 100.0% ± 0.0 pp | -20.00 | +0.0 pp |
| Reduced key reward | Q-learning | 500/500 | +96.00 ± 0.00 | 100.0% ± 0.0 pp | -20.00 | +0.0 pp |
| Reduced key reward | REINFORCE | 500/500 | +89.41 ± 0.85 | 100.0% ± 0.0 pp | -20.00 | +0.0 pp |

![Success and return for all robustness conditions](../experiments/results/robustness/comparison.png)

Figure 1. Observed means and sample SD across the five policy runs. The deterministic Value Iteration repeats use identical policies and the same environmental seeds, so the error bars do not capture variation across individual randomized rollouts.

## 3. Interpretation and concrete failures

Value Iteration maintained 500/500 escapes under every tested condition and had the highest mean return, sharing first place with Q-learning in the original and reduced-key conditions. With action slip, Value Iteration also ranked first on return and observed success. Varied starts changed the learner ranking. Q-learning escaped slightly more often than REINFORCE (55.2% versus 54.0%), but REINFORCE averaged a much higher return (−22.65 versus −136.59). Q-learning had 156 timeouts from varied starts and incurred repeated move costs. REINFORCE more often terminated at ghosts (222) instead of timing out (8). Different failure types help explain the ranking by return.

Exactly 20 return points were lost for every policy when the key reward fell. The trajectories and success counts stayed the same because rewards did not feed back into these frozen policies during evaluation. An escape still requires collecting the key.

1. **Varied start, Q-learning seed 101, episode 1302.** The agent started at (5,7) with no key. It moved left through (5,6) and (5,5), then entered the ghost at (5,4). The rollout failed in three moves with return −33. The final action was executed as intended.
2. **Action slip, Q-learning seed 104, episode 1312.** The agent had already collected the key. From (3,5) it intended to move right, but the variant executed Down into the ghost at (4,5). It failed on step 11 with return −11. The recorded trace contains one slipped action.

The full trajectories are in [failure_cases.json](../experiments/results/robustness/failure_cases.json). These findings concern the predefined start set and perturbation, on one map. Value Iteration's original model covers the relevant position-and-key states, while the model-free agents' estimates can be weak at states visited infrequently from S. This comparison does not establish performance on new maps or under stronger dynamics changes.

## 4. Reproduce the experiment

From an installed repository checkout with the shared requirements available:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -B -m haunted.robustness train --out experiments/local/robustness-run
python -B -m haunted.robustness evaluate --out experiments/local/robustness-run
```

The evaluation stage checks the map, base config, training plan, variant plan, frozen bundle and individual checkpoints against their freeze hashes. To verify a fixed-policy replay, copy the published freeze and ZIP to a fresh directory and run the evaluate command against that directory.

- [Variant definitions and seeds](../experiments/robustness_plan.json)
- [Evaluation implementation](../src/haunted/robustness.py)
- [Freeze manifest](../experiments/results/robustness/freeze.json) and [frozen policies](../experiments/results/robustness/frozen_policies.zip)
- [Raw outcomes](../experiments/results/robustness/episodes.csv), [summary](../experiments/results/robustness/summary.csv), and [evaluation manifest](../experiments/results/robustness/evaluation.json)
