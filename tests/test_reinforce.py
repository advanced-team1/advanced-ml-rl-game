
from random import Random

import pytest

from haunted.environment import Action, State, StepResult
from haunted.agents.reinforce import (
    ReinforceAgent,
    ReinforceHyperparameters,
    train,
)


def test_training_cycles_through_the_configured_environment_seeds():
    class RecordingEnv:
        def __init__(self):
            self.seeds = []

        def reset(self, *, seed):
            self.seeds.append(seed)
            return State((0, 0))

        def step(self, action):
            return StepResult(State((0, 1)), reward=1.0, terminated=True)

    env = RecordingEnv()
    result = train(env, seed=101, episodes=5, training_seeds=(101, 102, 103))
    assert env.seeds == [101, 102, 103, 101, 102]
    assert len(result.convergence) == 5


def test_probabilities_sum_to_one():
    agent = ReinforceAgent()
    state = State((1, 1))

    probabilities = agent.probabilities(state)

    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_probabilities_are_valid():
    agent = ReinforceAgent()
    state = State((1, 1))

    probabilities = agent.probabilities(state)

    assert all(0 <= p <= 1 for p in probabilities.values())


def test_action_selection_returns_valid_action():
    agent = ReinforceAgent()
    state = State((1, 1))

    action = agent.choose_action(state, Random(42))

    assert action in tuple(Action)


def test_update_changes_policy():
    agent = ReinforceAgent(
        params=ReinforceHyperparameters(learning_rate=0.001)
    )
    state = State((1, 1))

    before = agent.probabilities(state)

    trajectory = [
        (state, Action.RIGHT, 10.0),
        (state, Action.RIGHT, 10.0),
    ]

    agent.update_episode(trajectory)

    after = agent.probabilities(state)

    assert after[Action.RIGHT] > before[Action.RIGHT]


def test_empty_trajectory_raises_error():
    agent = ReinforceAgent()

    with pytest.raises(ValueError):
        agent.update_episode([])


def test_discounted_returns_are_calculated_correctly():
    agent = ReinforceAgent(
        params=ReinforceHyperparameters(gamma=0.5)
    )

    rewards = [1.0, 2.0, 3.0]

    returns = agent.calculate_discounted_returns(rewards)

    assert returns == pytest.approx([2.75, 3.5, 3.0])

def test_saved_policy_can_be_loaded_correctly(tmp_path):
    agent = ReinforceAgent(
        params=ReinforceHyperparameters(
            learning_rate=0.001,
            gamma=0.99,
            baseline_decay=0.9,
        )
    )

    state = State(position=(1, 1))

    agent.logits[state] = {
        action: float(index)
        for index, action in enumerate(agent.actions)
    }
    agent.state_baselines[state] = 12.5
    agent.state_visits[state] = 7
    agent.return_baseline = 8.5

    policy_path = tmp_path / "reinforce_policy.json"
    agent.save(policy_path)

    loaded = ReinforceAgent.load(policy_path)

    assert loaded.logits[state] == agent.logits[state]
    assert loaded.state_baselines[state] == 12.5
    assert loaded.state_visits[state] == 7
    assert loaded.return_baseline == 8.5
    assert loaded.params == agent.params

    assert loaded.probabilities(state) == pytest.approx(
        agent.probabilities(state)
    )
