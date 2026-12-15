# REINFORCE with stronger ghost penalties

Vary the hazard reward used in training. Evaluate every policy with the original hazard reward of -30 and the original episode cap.

Reconstructed pilot probe. The earlier audit records stronger ghost penalties, but its original penalty grid and raw runs are unavailable.

Each case uses three training seeds and three pilot episodes per policy. The evaluation uses sampled actions, the original map and rewards, and the 80-step cap. These are development results.

| Case | Escapes | Mean return |
| --- | ---: | ---: |
| hazard_-30 | 0/9 | -90.33 |
| hazard_-60 | 0/9 | -88.44 |
| hazard_-100 | 0/9 | -95.11 |

The [recorded pilot runs](../experiments/results/pilot/reinforce_branch_probe.json) contain each run's settings and episode outcomes.

## Reproduce

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -B experiments/reinforce_branch_probe.py
```
