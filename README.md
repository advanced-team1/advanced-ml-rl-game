# Haunted House Escape

AIE322 Advanced Machine Learning project. In this 2D gridworld, an agent collects a key and reaches the exit while avoiding ghosts and walls. The planned experiment compares Value Iteration, Q-learning, and tabular REINFORCE on the same game.

The headless environment provides seeded reset, movement, rewards, and episode completion. The repository also provides a shared evaluation interface and an optional Pygame map preview.

## Setup and verification

Use Python 3.12 and run these commands from the repository root. The headless commands use the standard library.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
$env:PYTHONPATH = (Resolve-Path .\src).Path
& .\.venv\Scripts\python.exe -B -m haunted check --config .\configs\base.json
& .\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

### macOS or Linux

```sh
python3.12 -m venv .venv
export PYTHONPATH="$PWD/src"
.venv/bin/python -B -m haunted check --config configs/base.json
.venv/bin/python -B -m unittest discover -s tests -v
```

### Run the headless environment

With `PYTHONPATH` set as above, run this Python example from the repository root. It follows the key and exit route on the default map.

```python
from haunted.config import load_config
from haunted.environment import Action, HauntedHouseEnv

env = HauntedHouseEnv(load_config("configs/base.json"))
env.reset(seed=101)
route = [Action.DOWN] * 4 + [Action.UP] * 2 + [Action.RIGHT] * 6 + [Action.UP] * 2
total_reward = 0
for action in route:
    outcome = env.step(action)
    total_reward += outcome.reward
    if outcome.terminated or outcome.truncated:
        print(outcome.success, total_reward)  # True 116.0
        break
```

### Optional map preview

On Windows, keep `PYTHONPATH` from the setup above and run:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -B -m haunted.rendering --config .\configs\base.json
```

On macOS or Linux, use `.venv/bin/python` in place of the PowerShell executable invocation. Press Esc or close the window to exit. The preview shows the map, start, collectibles, hazards, and exit. Player controls and policy replay are assigned to Member 6. [Pygame package and installation reference](https://pypi.org/project/pygame/2.6.1/).

## Project guide

- [Game design and rules](docs/game_design.md)
- [Architecture and interface contracts](docs/architecture.md)
- [Team ownership and integration handoffs](docs/team_ownership.md)
- [Handout requirements and acceptance evidence](docs/requirements_checklist.md)
- [Experiment protocol and run records](experiments/README.md)
- [Report outline](report/README.md) and [contribution log](report/contribution_log.md)

Edit `configs/base.json` to change the rewards, step limit, or map. Map paths are relative to the config file. Track small configuration and map revisions together. Local run data lives under `experiments/runs/` and generated figures, checkpoints, and videos live under `artifacts/`.
