# Haunted House Escape

AIE322 Advanced Machine Learning project. In this 2D gridworld, an agent collects a key and reaches the exit while avoiding ghosts and walls. The held-out experiment compares Value Iteration, Q-learning, and tabular REINFORCE on the same game.

The headless environment provides seeded reset, movement, rewards, and episode completion. The repository also provides a shared evaluation interface, keyboard play, and Pygame replay of trained policies.

## Setup and verification

Use Python 3.12 and run these commands from the repository root. The headless game and evaluation harness use the standard library. The setup below also installs the test suite, Pygame, and the PNG plotting tool.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path .\src).Path
& .\.venv\Scripts\python.exe -B -m haunted check --config .\configs\base.json
& .\.venv\Scripts\python.exe -B -m pytest -q
```

### macOS or Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
.venv/bin/python -B -m haunted check --config configs/base.json
.venv/bin/python -B -m pytest -q
```

### Windows troubleshooting

- If `py` is not recognized, install Python 3.12 from python.org with **Add python.exe to PATH** selected, close and reopen PowerShell, and use `python -m venv .venv` in place of `py -3.12 -m venv .venv`.
- If Python cannot import `haunted`, set `$env:PYTHONPATH = (Resolve-Path .\src).Path` again in the same PowerShell window.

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

### Solve with Value Iteration

The planner (`src/haunted/planner.py`) turns the game rules into an explicit transition model, and Value Iteration (`src/haunted/agents/value_iteration.py`) solves it exactly with no training episodes. With `PYTHONPATH` set as above, run:

```powershell
& .\.venv\Scripts\python.exe -B -m haunted.agents.value_iteration --config .\configs\base.json --gamma 0.99 --theta 1e-8 --out artifacts\value_iteration
```

On macOS or Linux:

```sh
.venv/bin/python -B -m haunted.agents.value_iteration --config configs/base.json --gamma 0.99 --theta 1e-8 --out artifacts/value_iteration
```

The run prints the number of states, sweeps, the final Bellman residual, and the model and solve times. It writes `policy.json` and `training_log.json` into the `--out` folder. On the default map it uses 50 states and 23 sweeps. Use the same `--gamma` as the other methods when comparing results (see the [experiment protocol](experiments/README.md)).

### Play or replay in Pygame

On Windows, keep `PYTHONPATH` from the setup above and run:

```powershell
& .\.venv\Scripts\python.exe -B -m haunted.rendering --config .\configs\base.json
```

Use the arrow keys or **WASD** to move. Press **R** to restart, or **Esc** to close. The status panel shows the current objective or episode ending, moves taken, and cumulative return.

Watch the saved Q-learning policy on the first pilot seed:

```powershell
& .\.venv\Scripts\python.exe -B -m haunted.rendering --agent q-learning --seed 201
```

Watch the REINFORCE checkpoint from the [held-out comparison](experiments/results/final/results.md) on seed 301:

```powershell
& .\.venv\Scripts\python.exe -B -m haunted.rendering --agent reinforce --seed 301
```

Select `--agent value-iteration` to replay the planner's saved policy. **Space** pauses or resumes replay. Use `--step-ms` to change the speed and `--policy` to load a compatible JSON policy file. Replay uses the same action selection and seed handling as the evaluator.

On macOS or Linux, use `.venv/bin/python` in place of the PowerShell executable invocation. [Phase 4 screenshots and demo](docs/phase4_demo.md).

## Project guide

- [Game design and rules](docs/game_design.md)
- [Architecture and interface contracts](docs/architecture.md)
- [MDP specification and planner transitions](docs/mdp_spec.md)
- [Value Iteration method, equations and settings](docs/value_iteration.md)
- [Team ownership and integration handoffs](docs/team_ownership.md)
- [Handout requirements and acceptance evidence](docs/requirements_checklist.md)
- [Experiment protocol and run records](experiments/README.md)
- [Phase 3 convergence analysis and PNG exports](docs/phase3_convergence.md)
- [REINFORCE failure analysis and two-stage training experiment](docs/reinforce_diagnosis.md)
- [Final report](report/README.md) and [contribution log](report/contribution_log.md)
- [Robustness bonus](report/robustness_bonus.md)
- [Presentation and submission handoff](docs/phase6_submission.md)

Edit `configs/base.json` to change the rewards, step limit, or map. Map paths are relative to the config file. Track small configuration and map revisions together. Local run data lives under `experiments/runs/` and generated figures, checkpoints, and videos live under `artifacts/`.
