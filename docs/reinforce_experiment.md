# REINFORCE training budget and learning-rate sweep

Re-run the training grid from the Phase 3 pilot sweep. Compare 2,000 and 10,000 episodes at each of five learning rates under the legacy update.

Reproduction of the grid in the original experiments/reinforce_pilot_sweep.py. The uniform-policy diagnostic remains in the original script.

Each case uses three training seeds and three pilot episodes per policy. The evaluation uses sampled actions, the original map and rewards, and the 80-step cap. These are development results.

| Case | Escapes | Mean return |
| --- | ---: | ---: |
| episodes_2000_lr_0.001 | 0/9 | -90.33 |
| episodes_10000_lr_0.001 | 0/9 | -15.00 |
| episodes_2000_lr_0.01 | 0/9 | -10.67 |
| episodes_10000_lr_0.01 | 0/9 | -7.00 |
| episodes_2000_lr_0.1 | 0/9 | -27.00 |
| episodes_10000_lr_0.1 | 0/9 | -27.00 |
| episodes_2000_lr_0.5 | 0/9 | -346.67 |
| episodes_10000_lr_0.5 | 0/9 | -346.67 |
| episodes_2000_lr_1 | 0/9 | -876.67 |
| episodes_10000_lr_1 | 0/9 | -876.67 |

The [recorded pilot runs](../experiments/results/pilot/reinforce_branch_probe.json) contain each run's settings and episode outcomes.

## Reproduce

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -B experiments/reinforce_branch_probe.py
```
