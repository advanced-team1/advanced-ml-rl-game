# REINFORCE reverse-start curriculum

The experiment trains on the usual `manor-v1` rules and evaluates every episode from the original start. During the early curriculum episodes, a shortest legal escape route supplies only the starting position and key status. The environment executes a prefix of that route before the learner begins sampling actions. The prefix consumes steps, and its rewards and actions stay outside the training update.

The first stage starts one move from the exit. Every 100 episodes the starting position moves one step back along the route. After 1,300 assisted episodes, the final 700 episodes start from `S`. The matched control starts from `S` for all 2,000 training episodes. Both use the same reward configuration, step cap, run seeds, training seed pool, learning rate of 0.02, and sampled pilot evaluation.

## Pilot outcome

| Training setup | Escapes | Mean return |
| --- | ---: | ---: |
| Matched control with ordinary start | 0 of 9 | -9.44 |
| Reverse-start curriculum | 9 of 9 | 112.33 |

The curriculum escaped on all three pilot seeds in each of the three independent training runs. The [pilot record](../experiments/results/pilot/reinforce_curriculum.json) lists every episode outcome. These seeds were used during development. The final comparison uses a later held-out evaluation.

The curriculum uses a legal route during training to construct starting states. Report it as a separate training variant alongside the original baseline so readers know what extra information it used. The default comparison plan and the saved baseline policy are still available for the original experiment.

## Run and replay

From the repository root after setting up Python and `PYTHONPATH` as described in the [README](../README.md#setup-and-verification):

```text
python -B -m haunted.reinforce_curriculum
python -B -m haunted.rendering --agent reinforce --policy artifacts/reinforce_curriculum/curriculum-seed-101-policy.json --seed 201
```

The first command reproduces the comparison and writes all six run policies and the pilot report. A [saved seed-101 curriculum policy](../artifacts/reinforce_curriculum/curriculum-seed-101-policy.json) is included for the replay command.
