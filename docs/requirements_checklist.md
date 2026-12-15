# Course requirements and acceptance evidence

Source: AIE322 Advanced Machine Learning Project handout, pages 1–7. The handout specifies **five members** and prints **12 December 2025** as the submission deadline. The supplied filename says Fall 2026. The six-person internal plan needs instructor confirmation. Member 6 owns both confirmations.

The status describes the evidence that exists in this checkout. Confirm the remaining rows before submission.

| Handout requirement | Owner(s) | Acceptance evidence | Status |
| --- | --- | --- | --- |
| 1.1 Original 2D game in Python | 1 | Game description and a working haunted-house gridworld | Headless game implemented |
| 1.2 State, actions, transitions, rewards, terminal conditions and assumptions | 1, 2 | Game design specification and simulator/model agreement tests | [MDP specification](mdp_spec.md) and [planner agreement tests](../tests/test_planner.py) |
| 1.3 Obstacles, reward collectibles and a high-reward goal | 1 | Validated map and gameplay checks covering each mechanic | Map and rules tested |
| 1.4 Design illustration and pseudocode or flowchart | 1 | Labeled grid, legend, and environment pseudocode in `game_design.md` | Grid and simulator pseudocode documented |
| 2.1 Working environment with reset, step, next state, reward, and episode completion | 1 | Headless interface tests for successful, failed, and truncated episodes | Implemented and tested |
| 2.2 Three from-scratch RL methods | 2, 3, 4 | Implementations and checked updates for Value Iteration, Q-learning, and REINFORCE | [Three agent implementations](../src/haunted/agents) and [unit tests](../tests) |
| 2.3 Shared game and rewards with comparable conditions | 1, 3, 5 | Versioned config, common policy evaluation, and a documented method-specific setup | [Comparison on shared evaluation rules](../experiments/results/final/results.md) |
| 2.4 Readable code, comments, and run instructions | 1–6 | Clean-clone verification, documented modules, and clear comments on rules, updates, and experiments | [Clean-clone verification](phase6_verification.md) |
| 2.5 Visualization or demonstration | 6 | Playable game or policy replay and captioned screenshot or recorded demo | [Manual play, three policy replays, and captured evidence](phase4_demo.md) |
| 3.1 Held-out, shared evaluation episodes | 5 | Freeze record and matching evaluation episode seeds across agents | [Freeze manifest](../experiments/results/final/final-freeze.json) and [per-episode outcomes](../experiments/results/final/episode_outcomes.csv) |
| 3.2 Mean reward, success, convergence, and training time or other justified efficiency measure | 2–5 | Per-run records, table, and plots, including planner sweep/residual data | [Metrics and convergence figures](../experiments/results/final/results.md) |
| 3.3 Run or episode counts and variability | 5 | Repetition and episode counts plus per-metric standard deviation or range when repeated | [Repeated runs and between-run variation](../experiments/results/final/comparison_table.csv) |
| 3.4 Compare algorithms with tables, plots, and evidence-based conclusions | 5, 4 | Labeled comparison table and convergence plots, with conclusions by metric | [Held-out comparison](../experiments/results/final/results.md) |
| 3.5 Challenges, limitations, and effects of design and hyperparameters | 1–5 | Analysis of rewards, state encoding, hyperparameters, and method-specific differences | [Final report](../report/README.md) and [root-cause analysis](reinforce_diagnosis.md) |
| 4.1–4.7 One professional report with all seven named sections | 4, all | Complete report with equations, results, figures, references and team evidence | [Word and PDF](../report/README.md) |
| 5.1–5.2 Team organization and contribution log | 6, all | Confirmed team size and dated entries linking each person's actual work | [Contribution log](../report/contribution_log.md). Instructor and member confirmations are pending. |
| 5.3 Presentation and individual questions | 6, all | Rehearsal and individual explanations of the overall project and each member's work | [Deck and discussion guide](../presentation/rehearsal.md). Live rehearsal is pending. |

| 6 Optional robustness bonus | Project integration | Three one-factor test variants with frozen checkpoints, 100 episodes per run per condition, variability, plots and two failure traces | [Bonus supplement and raw data](../report/robustness_bonus.md) |

The [submission procedure](phase6_submission.md) archives the source, run instructions, demo, final report and contribution log.
