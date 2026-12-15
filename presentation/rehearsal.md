# Presentation rehearsal and individual questions

Use [the PowerPoint deck](haunted_house_escape.pptx). The timings below are a rehearsal target. Member 6 adjusts them to the slot confirmed by the instructor.

| Segment | Presenter | Target | Evidence or handoff |
| --- | --- | ---: | --- |
| 1–2. Objective, map and MDP | Member 1 | 1:15 | Trace the key and exit route and explain the state, reward and ending conditions. |
| 3. Value Iteration | Member 2 | 0:50 | Explain use of the transition model and the 23 Bellman sweeps. |
| 4. Q-learning | Member 3 | 0:50 | Explain the target, exploration schedule, and greedy evaluation. |
| 5–6. REINFORCE and diagnosis | Member 4 | 1:30 | Explain sampled actions, return-to-go, the two-stage fix and development outcomes. |
| 7–8. Held-out evaluation and comparison | Member 5 | 1:15 | Explain the freeze, repeated runs, variability, and limitations. |
| 9–10. Demo and conclusions | Member 6 | 1:20 | Play the REINFORCE replay on seed 301, show the captured fallback, then close. |

Total target is **7 minutes**, with individual discussion afterward. If the instructor asks about the optional bonus, Member 5 presents slide 11 after the core deck. Every member should be ready to explain the whole project and open one artifact showing their own contribution. Record one remaining issue and one clear handoff after the first rehearsal.

## Rehearsal checks

- Confirm the presenter for each segment and the names for the report's contribution table.
- Run the [setup commands](../README.md#setup-and-verification) on the machine that will present. Test the [REINFORCE demo](../docs/phase4_demo.md) with the room display and open the [fallback recording](../artifacts/phase4/q-learning-replay.gif).
- Cross-check the narration and labels against the [final results](../experiments/results/final/results.md) and review the prompts below without reading the slides.
- Save the rehearsal time, attendees, test revision and any fixes with the Team Lead.

## Questions by member

| Member | Question | Points to cover |
| --- | --- | --- |
| 1 | Why does the state include the key status? What ends an episode? | The same position has different legal next outcomes before and after the key. Escape and ghost contact terminate. The step cap truncates. |
| 2 | What information does Value Iteration need and how do we know it converged? | Shared transition and reward model, Bellman optimality updates, residual tolerance, 23 sweeps on this model. Report model-building and solve time separately. |
| 3 | How does the Q-learning target handle the end of an episode? | Update toward reward plus the discounted next-state maximum while continuing. Terminal and truncated rollouts use the measured immediate reward target in this project's episodic setup. Explain epsilon-greedy training and greedy evaluation. |
| 4 | What does REINFORCE update and why did its baseline fail to escape? | A softmax policy with a table of logits. The sampled gradient weights taken actions by return-to-go minus the state baseline. Rare escape rewards and the relative returns of quick failures made the original policy settle on losing routes. A success-only warm-up followed by original rewards produced the evaluated policy. |
| 5 | What does held-out mean here, and what does 90/90 establish? | Models and action rules were fixed first. Seeds 301–330 were used only for evaluation. Three runs per method yield 90 rollouts each. The evidence covers the fixed map. Value Iteration repeats mainly characterize timing. |
| 6 | How does the demo connect to the experiment, and what was verified for release? | The viewer steps the headless environment and loads a frozen policy. Show the default REINFORCE checkpoint and how to restart. Identify the evidence in the source archive, the demo, and the team contribution log. |

## Questions for everyone

- **Which method won?** All three tied on success. Value Iteration and Q-learning tied for mean return at +116.00. Value Iteration had the shortest measured end-to-end time for this small known model. REINFORCE averaged +110.24 and took more steps.
- **How were methods compared fairly?** Same map, start, evaluation rewards, cap and seeds. Explain the different action rules, training budgets, planner model access and warm-up objective.
- **What else was tried?** The development evidence includes training-budget and learning-rate changes, entropy, hazard penalties, a longer cap, the gradient-only update, and the assisted-start curriculum. The [branch index](https://github.com/advanced-team1/advanced-ml-rl-game/blob/docs/reinforce-experiment-index/report/reinforce_experiments.md) identifies each record.
- **What would you test next?** Try unseen layouts or new starting conditions and repeat with more training seeds to measure variability.
- **What did you do personally?** Explain one design decision, one test or result, and where the supporting artifact lives. Use the [contribution log](../report/contribution_log.md).
