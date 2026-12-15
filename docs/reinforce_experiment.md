# REINFORCE with a longer training timeout

Compare training episode caps of 80, 120, and 160 steps. Every pilot evaluation uses the original 80-step cap.

New pilot run for the proposed timeout change. No original timeout-specific experiment record was present.

Each case uses three training seeds and three pilot episodes per policy. The evaluation uses sampled actions, the original map and rewards, and the 80-step cap. These are development results.

| Case | Escapes | Mean return |
| --- | ---: | ---: |
| training_cap_80 | 0/9 | -90.33 |
| training_cap_120 | 0/9 | -81.11 |
| training_cap_160 | 0/9 | -77.00 |

The [recorded pilot runs](../experiments/results/pilot/reinforce_branch_probe.json) contain each run's settings and episode outcomes.

## Reproduce

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -B experiments/reinforce_branch_probe.py
```
