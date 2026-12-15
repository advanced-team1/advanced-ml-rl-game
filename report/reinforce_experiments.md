# REINFORCE experiments for the final report

## Adopted training method

The team integrated [PR #12](https://github.com/advanced-team1/advanced-ml-rl-game/pull/12) from `experiment/reinforce-root-cause`. The merged method applies the discounted policy-gradient update with a 2,000-episode success-only warm-up, followed by 2,000 episodes on the original rewards, all from the regular starting state. It recorded **90/90 escapes** and a mean return of **+110.24** in the [held-out comparison](https://github.com/advanced-team1/advanced-ml-rl-game/blob/0b0030be62a47f012ad1df4a505b203029eaf537/experiments/results/final/results.md). Merge commit `0b0030b` preserves the [evaluated revision](https://github.com/advanced-team1/advanced-ml-rl-game/commit/0bdfa5344955113b08058ec99d106aa0e2a694b5).

## Development experiments

| Experiment | Branch | Sampled pilot outcome | Evidence revision |
| --- | --- | --- | --- |
| Longer training and learning-rate sweep | [`experiment/reinforce-budget-lr-sweep`](https://github.com/advanced-team1/advanced-ml-rl-game/tree/experiment/reinforce-budget-lr-sweep) | 0/9 per setting across 10 settings | [`d63fdb2`](https://github.com/advanced-team1/advanced-ml-rl-game/blob/d63fdb2c1223a9c39898ae0dd912159cbf33de2f/docs/reinforce_experiment.md) |
| Entropy bonus | [`experiment/reinforce-entropy`](https://github.com/advanced-team1/advanced-ml-rl-game/tree/experiment/reinforce-entropy) | 0/9 per setting across 4 settings | [`cdd39c9`](https://github.com/advanced-team1/advanced-ml-rl-game/blob/cdd39c959409cefbdd2a0f958bd055e4a15f2cbc/docs/reinforce_experiment.md) |
| Stronger ghost penalties | [`experiment/reinforce-ghost-penalty`](https://github.com/advanced-team1/advanced-ml-rl-game/tree/experiment/reinforce-ghost-penalty) | 0/9 per setting across 3 settings | [`0f8e75c`](https://github.com/advanced-team1/advanced-ml-rl-game/blob/0f8e75cb6e4d3da80d364aea4a16e713e2568d20/docs/reinforce_experiment.md) |
| Longer training timeout | [`experiment/reinforce-longer-timeout`](https://github.com/advanced-team1/advanced-ml-rl-game/tree/experiment/reinforce-longer-timeout) | 0/9 per setting across 3 settings | [`9f3cc06`](https://github.com/advanced-team1/advanced-ml-rl-game/blob/9f3cc069c611b4a0765b19df56d633d6e7544dea/docs/reinforce_experiment.md) |
| Discounted-gradient correction alone | [`experiment/reinforce-gradient-only`](https://github.com/advanced-team1/advanced-ml-rl-game/tree/experiment/reinforce-gradient-only) | 0/9 pilot | [`631ac23`](https://github.com/advanced-team1/advanced-ml-rl-game/blob/631ac232e4351809a07e901500cfdd172dd4a3aa/docs/reinforce_experiment.md) |
| Reverse-start curriculum | [`experiment/reinforce-curriculum`](https://github.com/advanced-team1/advanced-ml-rl-game/tree/experiment/reinforce-curriculum) | 9/9 pilot (matched control 0/9) | [`6aba964`](https://github.com/advanced-team1/advanced-ml-rl-game/blob/6aba9642965e4aaedefac2e440aa8dfbc1868c2d/docs/reinforce_curriculum.md) |

Each development branch is preserved independently. The curriculum used assisted starts in early training, then evaluated from the regular start. Its 9/9 result came from the development seeds. The held-out result above comes from the adopted method.

The budget and learning-rate grid reproduces the existing Phase 3 sweep. The archived gradient-only rerun matches all nine pilot rollouts in the original root-cause audit. The entropy and ghost-penalty results are documented reconstructions because the earlier probes lack exact settings and raw run records. The longer-timeout result is a new development pilot for the proposed change.

Use these records in the Challenges and Limitations section. Cite the held-out report for final performance on the fixed map. See the [root-cause analysis](https://github.com/advanced-team1/advanced-ml-rl-game/blob/0b0030be62a47f012ad1df4a505b203029eaf537/docs/reinforce_diagnosis.md) for how rare escape rewards and cheaper failures affected the original policy.
