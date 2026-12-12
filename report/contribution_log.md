# Team contribution log

Each member adds one row per completed task with specific work, verification, and an evidence link. The Team Lead checks entries before the report and submission. The rows below are placeholders.

| Member | Date | Task or issue | Specific contribution | Verification or result | Evidence link |
| --- | --- | --- | --- | --- | --- |
| Member 1 | 2026-12-05 | Phase 1 game environment | Designed the manor grid and implemented seeded reset, key-gated escape, ghost collisions, movement rewards, and the episode cap. | Verified the 14-action escape, wall and locked exit handling, ghost failure, truncation, and reset. | [Environment](../src/haunted/environment.py), [design](../docs/game_design.md), [tests](../tests/test_environment.py) |
| Member 2 | 2026-12-12 | Phase 1 planner transitions and MDP spec | Wrote the MDP specification and pseudocode, implemented planner transitions (state space, deterministic transitions, absorbing terminal states) using the same rules as step(). | Planner matches the environment rules for every state and action, and for 300 random rollouts through step(); the best route returns 116. | [planner](../src/haunted/planner.py), [spec](../docs/mdp_spec.md), [tests](../tests/test_planner.py) |
| Member 2 | 2026-12-12 | Phase 2 Value Iteration | Implemented Value Iteration on the planner model, saved the policy and training log (sweeps, Bellman residuals, model and solve time), and documented the update equation and hyperparameters. | Converges in 23 sweeps; the frozen policy succeeds with return 116 on the training and pilot seeds. | [agent](../src/haunted/agents/value_iteration.py), [tests](../tests/test_value_iteration.py), [docs](../docs/value_iteration.md) |
| Member 3 | 2026-12-11 | Phase 2 Q-learning & shared runner (PR #2) | Implemented the Tabular Q-Learning agent, JSON policy serialization, shared training runner, unit tests, and trained artifacts on `manor-v1`. | Passed 8/8 unit tests (`0.102s`) and trained 3,000 episodes (`0.2739s`), achieving `+116.00` pilot mean return and `100%` success in 14 steps. Reproduced policy and learning curve from base commit `e2a3b66`. | [Q-Learning](../src/haunted/agents/q_learning.py), [runner](../src/haunted/training.py), [tests](../tests/test_q_learning.py), [policy](../artifacts/q_learning_policy.json), [log](../artifacts/q_learning_training.json) |
| Member 4 | | | | | |
| Member 5 | | | | | |
| Member 6 | | | | | |
