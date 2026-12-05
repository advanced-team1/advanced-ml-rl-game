# Team ownership and handoffs

The internal plan has six members. Member 6 is Team Lead and owns GitHub administration and the full PR workflow, including access, issues, branches, review assignment, checks, conflict coordination, merges, and releases. The repository owner handles settings that require their permissions. The course brief specifies five members. Member 6 will confirm eligibility and the deadline with the instructor.

| Member | Technical ownership | First task and evidence | Integration handoff |
| --- | --- | --- | --- |
| 1 | Game rules, `environment.py`, maps, config, and design docs | Implement seeded `reset()` and add a test for start position and initial collectible mask. | Agree on the rules and shared transition kernel with Member 2. Give Members 3–6 a tested environment API. |
| 2 | `agents/value_iteration.py`, model cross-checks, and planner analysis | Hand-calculate one Bellman update on a tiny map and turn it into a test. Present the residual plot and model assumptions. | Validate model outcomes with Member 1, then give Members 5 and 6 an evaluable policy and sweep logs. |
| 3 | `agents/q_learning.py` and `training.py` runner | Implement and test one Q-learning update with a known terminal target. Record the exploration setup and training logs. | Agree on runners and policy outputs with Member 4. Give Member 5 the frozen policy and run records. |
| 4 | `agents/reinforce.py` and report integration | Implement discounted returns and test them on a short trajectory. Explain policy sampling and training variance in the presentation. | Deliver the frozen policy and episode series to Member 5. Gather method sections, equations, and references for the final report. |
| 5 | `evaluation.py`, experiment protocol, comparison and plots | Write and test the pilot/final seed freeze and validation procedure. Record the metric definitions and comparison limits. | Agree on the protocol with Members 1–4 and return verified tables, plots, and logs to Member 4. |
| 6 | Team lead, GitHub/PRs, `rendering.py`, demo and release package | Render a fixture agent state over the map preview and record a smoke test. Add keyboard play once Member 1 publishes the environment. | Get policies from Members 2–4 and evaluation context from Member 5. Coordinate the release, clean-clone verification, and submission. |

Every member contributes to design, implementation, testing, analysis, and the presentation. Record task IDs, results, and evidence links in the [contribution log](../report/contribution_log.md). During rehearsal each member explains the game, the three methods, the comparison, and their own work.
