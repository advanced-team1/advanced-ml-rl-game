# Individual Question Prompts

Phase 6 deliverable (Member 2). Each member should be able to explain the whole project and their own work. Practise answering these aloud in about one minute each.

## Whole project (everyone)

1. What problem does the project solve, and what are the rules of the haunted house (map, key, ghosts, exit, rewards, step limit)?
2. Describe the MDP: state, actions, transitions, rewards and termination. Why is the step limit treated as truncation and not as a normal terminal state?
3. Which of the three methods uses a model of the game and which learn from experience? What does each one need as input?
4. How were the methods compared fairly (same game, same seeds, held-out episodes, same metrics)? Which method leads on each metric and why?
5. What are the limits of this study (one small deterministic map, tabular methods, static ghosts), and what would change with moving ghosts or a bigger map?
6. How do you reproduce the results from a clean clone (commands, versions, seeds)?
7. What does the robustness bonus (`report/robustness_bonus.md`) test, and what does it show about the three methods?

## Member 1: game environment

- How does `step()` order the events (move, blocked, ghost, exit, key pickup, step limit), and why does that order matter?
- Why can the agent not farm the key, and why is the exit locked until a key is held?
- How do the reward values make the best route (14 steps, return 116) better than risky or slow routes?

## Member 2: planner and Value Iteration

Short model answers are included for Member 2's own work.

**Why was a separate planner needed?**
Value Iteration needs the full model, meaning every next state and reward for every state and action. The environment only gives one sampled step at a time. The planner (`src/haunted/planner.py`) lists all states and returns the outcomes of every `(state, action)` using the same rules as `step()`.

**What is the state space?**
A state is `(position, collected_mask, hazard_phase)`. Starting from the start tile there are 50 reachable states (23 without the key, 27 with it), 5 of them terminal. `hazard_phase` is always 0 because ghosts are static.

**How do you know the planner matches the game?**
`tests/test_planner.py` compares it with the environment rules for every state and action, and with 300 random rollouts through the real `step()`. It also checks that probabilities sum to 1, the state space is closed, and the best route returns 116.

**Why are terminal states absorbing with reward 0?**
So that the value of a finished game stays 0 and the Bellman updates stay finite. Entering a ghost or the exit already pays its reward on the move that ends the episode.

**How is the step limit handled?**
The step counter is not part of the state. Value Iteration solves the game without the limit, which is valid because the best route needs 14 steps and the limit is 80. Truncation only applies when policies are run in `step()`.

**Write the update and the stopping rule.**
`V_{k+1}(s) = max_a sum_{s'} P(s'|s,a) [R(s,a,s') + gamma V_k(s')]`. All states are updated from the previous sweep. Stop when the largest change (Bellman residual) is below theta = 1e-8. The run needed 23 sweeps.

**What are the results and the settings?**
With gamma = 0.99 the start state has value about 103.74. With gamma = 1 it is exactly 116, the return of the best route. The frozen policy succeeds on the training and pilot seeds with return 116. Ties between equal actions go to UP, RIGHT, DOWN, LEFT in that order. (Confirm with Member 3 that gamma matches Q-learning.)

**How does the Pygame replay with `--agent value-iteration` work?**
It loads the saved Value Iteration policy and picks its action in each state with the same action selection and seed handling as the evaluator, so the demo matches the evaluated behaviour.

**Why is Value Iteration not "learning"?**
It uses no samples or seeds; it solves the model directly. Its cost is reported in two parts: model time (build the planner and transition table) and solve time (the sweeps).

**What would break with moving ghosts?**
Transitions would become probabilistic, `hazard_phase` would change, and the state space would grow. The planner already returns a list of `(probability, outcome)` so it can represent this.

## Member 3: Q-learning and the shared runner

- What is the Q-learning update, and what do the learning rate, discount and exploration rate do?
- How do the shared runner and training seeds make runs repeatable, and how many runs were repeated?
- Why does Q-learning need many episodes while Value Iteration needs 23 sweeps?

## Member 4: REINFORCE and the report

- What is the REINFORCE objective and update, and why is it high-variance?
- How do convergence curves differ for Q-learning (reward by episode) and Value Iteration (Bellman residual by sweep)?
- Which settings did you choose for REINFORCE and why?
- What did the failure analysis (`docs/reinforce_diagnosis.md`) find, and what did the two-stage training experiment change?

## Member 5: validation and evaluation

- How were the held-out seeds kept separate from training and pilot seeds?
- What metrics are reported (mean return, success rate, training time, variability), and why are they enough to compare the three methods?
- How were successful, failed and truncated episodes smoke-tested?

## Member 6: visualization, release and team lead

- How does the visualization replay a trained policy, and how does it stay consistent with the headless environment?
- How are branches, pull requests and releases managed, and what is in the final submission?
- How does the contribution log connect each member's work to evidence?
