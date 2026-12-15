# Phase 3 convergence analysis

Source: the [shared pilot report](../experiments/results/pilot/results.md) and its [series summary](../experiments/results/pilot/series_summary.json). The pilot used three episodes per run and three runs per method on `manor-v1`.

| Metric | Pilot result | Interpretation |
| --- | --- | --- |
| Mean return and success | Value Iteration and Q-learning tied at +116 and 100%. REINFORCE averaged -90.33 and 0%. | Both leading policies took the optimal 14-action route. All nine sampled REINFORCE episodes ended at a ghost. |
| End-to-end training time | Value Iteration was fastest (0.0180 s including model build), followed by Q-learning (0.3534 s), then REINFORCE (1.0844 s). | These are measurements on the machine recorded in the pilot report. Value Iteration uses the transition model, while the learners have different episode budgets. |
| Convergence | Value Iteration reached residual 0 after 23 sweeps with gamma 0.99. Q-learning's training returns settled near the successful-route reward. REINFORCE's return improved during training, with no successful pilot rollout. | Compare the two learners per training episode and Value Iteration on its own sweep axis. The training curves include exploration and use a different metric from the pilot evaluation. |

The Phase 3 baseline keeps the current REINFORCE settings and sampled action rule in [experiments/plan.json](../experiments/plan.json). The pilot learning-rate and episode-budget sweep found no successful setting, so the baseline comparison reports the weak REINFORCE result. Use the approved training seed pool for each run, and keep the final episodes for the held-out evaluation.

Regenerate the [training-return plot](../artifacts/convergence_comparison.png) and [Value Iteration residual plot](../artifacts/value_iteration_residual.png) from the shared pilot records:

```text
python -B plot_convergence.py --phase pilot
```

The [held-out comparison](../experiments/results/final/results.md) uses the [success-warm-up REINFORCE plan](../experiments/plan_reinforce_success.json) with the same Value Iteration and Q-learning settings. It records 90 escapes out of 90 episodes per method. Use the final report and its plots for the final comparison, and the pilot numbers above for historical context.
