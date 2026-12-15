# Phase 4 game demonstration

Run from the repository root after [setup](../README.md#setup-and-verification).

```powershell
& .\.venv\Scripts\python.exe -B -m haunted.rendering
& .\.venv\Scripts\python.exe -B -m haunted.rendering --agent q-learning --seed 201
& .\.venv\Scripts\python.exe -B -m haunted.rendering --agent reinforce --seed 301
```

| Mode | Controls |
| --- | --- |
| Keyboard | Arrow keys or WASD to move, R to restart, Esc to quit |
| Saved policy | Space to pause/resume, R to restart with the same seed, Esc to quit |

Saved-policy replay supports `value-iteration`, `q-learning`, and `reinforce`. Each mode displays the real state from `HauntedHouseEnv`, including the key, exit lock, total return, and episode outcome. By default, REINFORCE replays the seed-101 checkpoint from the [held-out comparison](../experiments/results/final/results.md) and samples actions according to its [evaluation plan](../experiments/plan_reinforce_success.json). To view the original baseline, add `--policy artifacts/reinforce_state_baseline_policy.json`.

## Evidence

All captures use `manor-v1` and the project's Pygame renderer. The Q-learning replay uses the [saved Q-learning policy](../artifacts/q_learning_policy.json) and pilot seed `201`. It collects the key, unlocks the exit, and escapes in **14 moves** with **+116 return**.

| Capture | What it shows |
| --- | --- |
| [Keyboard screenshot](../artifacts/phase4/keyboard-key-collected.png) | Four downward keyboard moves move the player to the key. The exit unlocks and the score panel shows +26. |
| [Replay screenshot](../artifacts/phase4/q-learning-escape.png) | The Q-learning replay reaches the exit and shows the terminal success and total return. |
| [Short replay GIF](../artifacts/phase4/q-learning-replay.gif) | The entire Q-learning episode rendered from reset through escape. |
| [REINFORCE replay screenshot](../artifacts/phase4/reinforce-escape.png) | The default REINFORCE replay escapes in 16 moves with +94 return on held-out seed 301. |
