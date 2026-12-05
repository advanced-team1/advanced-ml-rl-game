# Haunted House Escape

AIE322 Advanced Machine Learning project. The team will build an original 2D gridworld where an agent collects rewards, avoids hazards, and finds the exit. The experiment compares Value Iteration, Q-learning, and tabular REINFORCE on the same game.

This foundation runs a headless config and map check, tests the shared evaluation interface, and provides an optional Pygame map preview. Gameplay, the three from-scratch agents, training runs, and results are team implementation tasks.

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

### Optional map preview

On Windows, keep `PYTHONPATH` from the setup above and run:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -B -m haunted.rendering --config .\configs\base.json
```

On macOS or Linux, use `.venv/bin/python` in place of the PowerShell executable invocation. Press Esc or close the window to exit. The preview shows the map, start, collectibles, hazards, and exit. Player controls and policy replay are assigned to Member 6. [Pygame package and installation reference](https://pypi.org/project/pygame/2.6.1/).

## Project guide

- [Game design and open gameplay decisions](docs/game_design.md)
- [Architecture and interface contracts](docs/architecture.md)
- [Team ownership and integration handoffs](docs/team_ownership.md)
- [Handout requirements and acceptance evidence](docs/requirements_checklist.md)
- [Experiment protocol and run records](experiments/README.md)
- [Report outline](report/README.md) and [contribution log](report/contribution_log.md)

Edit `configs/base.json` to change the draft rewards, step limit, or map. Map paths are relative to the config file. Track small configuration and map revisions together. Local run data lives under `experiments/runs/` and generated figures, checkpoints, and videos live under `artifacts/`.
