# REINFORCE discounted-gradient correction only

Apply the discounted start-state update with the original game rewards for 4,000 episodes. Reset the baselines after episode 2,000 as in the original diagnostic. The run uses a learning rate of 0.0005.

Original audit evidence is archived alongside a reproduction checked against every saved pilot rollout.

Each case uses three training seeds and three pilot episodes per policy. The evaluation uses sampled actions, the original map and rewards, and the 80-step cap. These are development results.

| Case | Escapes | Mean return |
| --- | ---: | ---: |
| corrected_return | 0/9 | -10.67 |

The [recorded pilot runs](../experiments/results/pilot/reinforce_branch_probe.json) contain each run's settings and episode outcomes.

## Reproduce

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -B experiments/reinforce_branch_probe.py
```

See the [original audit records and checkpoint references](../experiments/results/pilot/reinforce_gradient_original.json).
