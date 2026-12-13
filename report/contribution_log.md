# Team contribution log

Each member adds one row per completed task with specific work, verification, and an evidence link. The Team Lead checks entries before the report and submission.

| Member | Date | Task or issue | Specific contribution | Verification or result | Evidence link |
| --- | --- | --- | --- | --- | --- |
| Member 1 | 2026-12-05 | Phase 1 game environment | Designed the manor grid and implemented seeded reset, key-gated escape, ghost collisions, movement rewards, and the episode cap. | Verified the 14-action escape, wall and locked exit handling, ghost failure, truncation, and reset. | [Environment](../src/haunted/environment.py), [design](../docs/game_design.md), [tests](../tests/test_environment.py) |
| Member 2 | | | | | |
| Member 3 | | | | | |
| Member 4 | 2026-12-13 | Phase 2 — Tabular REINFORCE | Implemented tabular REINFORCE with a state-dependent baseline, softmax action selection, discounted returns, policy-gradient updates, and policy save/load. Added a reproducible training runner using the shared configuration and separate training and pilot seeds. | All 7 REINFORCE tests passed. Full suite: 42 passed, 12 subtests passed in 0.68s. Training: 2000 episodes in 1.62 seconds. Pilot evaluation: mean return -77.00, success rate 0% on seeds 201, 202, 203. | [Agent](../src/haunted/agents/reinforce.py), [Tests](../tests/test_reinforce.py), [Runner](../run_reinforce.py), [Policy](../artifacts/reinforce_state_baseline_policy.json), [Results](../artifacts/reinforce_state_baseline_results.json) |
| Member 5 | | | | | |
| Member 6 | | | | | |