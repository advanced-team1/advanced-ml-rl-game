# REINFORCE root-cause audit

## What failed

The audited baseline is `c7307b9`. The map, headless game, policy loading, and sampled evaluator all reproduce the original pilot behavior. A successful route exists and earns +116 in 14 moves. The legacy pilot reached the exit in 0 of 9 episodes.

Observed training on the shared configuration collected the key in 4,048 of 6,000 episodes, but escaped only 57 times. With the saved policy at the key, exact propagation through the shared transition rules gives these conditional outcomes:

| First action after the key, then continue with the saved policy | Chance of escape | Expected remaining return |
| --- | ---: | ---: |
| Up toward the exit corridor | 2.46% | -114.20 |
| Right toward the lower ghost | 0.10% | -51.78 |

The saved policy assigns more probability to the second move. With its current downstream actions, a quick loss can cost less than a long exploration attempt. The game rules permit a key-then-ghost return of -7 and a best timeout return of -50, while the winning reward appears rarely during exploration. The environment still ranks a clean escape highest.

## What the update audit found

The legacy update discounts the reward-to-go, averages the gradient by the length of the sampled trajectory, and omits the additional timestep discount. For the discounted start-state objective, the score term at timestep `t` uses `gamma ** t` and the trajectory terms are summed. Dividing each trajectory by its own action-dependent length changes the estimator. The experimental update implements the discounted start-state form and keeps the legacy update available by default. [Sutton and Barto, Chapter 13](https://web.stanford.edu/class/psych209/Readings/SuttonBartoRL.pdf#page=289).

An update correction alone still produced 0 pilot wins. A longer run, entropy-only probes, and stronger ghost penalties also produced 0 wins in the tested screens. The matched comparison below isolates the effect of giving a successful escape its own training signal.

## Matched pilot comparison

All variants trained for 4,000 episodes per run, started every episode from `S`, and used the same game dynamics, action cap, and training seed pool. Evaluation always sampled the policy on the **original reward configuration** and the same three pilot seeds. The two corrected variants used a learning rate of 0.0005. The legacy variant retained the original plan's 0.001 rate.

| Variant | Pilot escapes | Pilot mean return | Exact mean escape probability |
| --- | ---: | ---: | ---: |
| Legacy update and original return | 0/9 | -33.44 | 0.12% |
| Corrected update and original return | 0/9 | -10.67 | 0.01% |
| Success warm-up followed by original return | 9/9 | +106.22 | 99.72% |

The successful variant used 2,000 episodes with a training signal of +100 at a real escape and zero otherwise. It then used 2,000 episodes with the original rewards to improve the route and reduce unnecessary actions. Both stages started from `S`, with moves sampled from the learner. No route prefix or alternative start was supplied.

As a robustness check, the frozen training setup was repeated with five additional action RNG seeds (104–108). Exact success probabilities ranged from **99.50% to 99.73%**. The exact check sums probability over modeled trajectories from the fixed start and cap. It uses the transition model for diagnosis only; the training runs learn from environment rollouts. Final held-out evaluation remains separate from these development checks.

## Reproduce the audit

After the repository [setup](../README.md#setup-and-verification), run both commands from the project root:

```text
python -B -m haunted.reinforce_diagnosis --extra-action-seeds 104 105 106 107 108
python -B -m haunted.rendering --agent reinforce --policy artifacts/reinforce_diagnosis/success_then_return-seed-101-policy.json --seed 201
```

See the [recorded pilot results](../experiments/results/pilot/reinforce_diagnosis.json). The experimental command writes all policies and its report to `artifacts/reinforce_diagnosis/`. The shared comparison plan identifies the original baseline.

## Compare the candidate on held-out episodes

Use the separate plan to run the two-stage candidate alongside the standard Value Iteration and Q-learning settings. Run each command from the project root in order.

```text
python -B -m haunted.comparison --plan experiments/plan_reinforce_success.json --runs experiments/runs/reinforce-success train --phase final
python -B -m haunted.comparison seeds --out experiments/local/final_seeds.json
python -B -m haunted.comparison --plan experiments/plan_reinforce_success.json --runs experiments/runs/reinforce-success evaluate --phase final --seeds experiments/local/final_seeds.json
python -B -m haunted.comparison --plan experiments/plan_reinforce_success.json --runs experiments/runs/reinforce-success report --phase final --out experiments/local/reinforce-success-final
```

The freeze records the training variant, the action rule and each policy digest before evaluation. The REINFORCE convergence plot tracks the original game return even during the success-only warm-up. The held-out episodes use the same original map, rewards and time limit for all three methods.

The [held-out comparison](../experiments/results/final/results.md) records 90 escapes out of 90 episodes for this REINFORCE variant, with mean return 110.24. The evaluated checkpoints matched the three pilot checkpoints before the final seed release. See the [freeze manifest](../experiments/results/final/final-freeze.json) and the [seed release](../experiments/results/final/final_seeds.json) for provenance.
