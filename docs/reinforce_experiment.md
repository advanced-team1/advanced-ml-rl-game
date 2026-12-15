# REINFORCE entropy bonus

Add an entropy bonus to encourage a broader action distribution while keeping the environment and all other training settings fixed.

Reconstructed pilot probe. The earlier audit records an entropy-only screen, but its original coefficients and raw runs are unavailable.

Each case uses three training seeds and three pilot episodes per policy. The evaluation uses sampled actions, the original map and rewards, and the 80-step cap. These are development results.

| Case | Escapes | Mean return |
| --- | ---: | ---: |
| entropy_0 | 0/9 | -90.33 |
| entropy_0.01 | 0/9 | -90.33 |
| entropy_0.1 | 0/9 | -90.33 |
| entropy_1 | 0/9 | -83.89 |

The [recorded pilot runs](../experiments/results/pilot/reinforce_branch_probe.json) contain each run's settings and episode outcomes.

## Reproduce

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -B experiments/reinforce_branch_probe.py
```
