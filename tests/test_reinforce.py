
from random import Random

import pytest

from haunted.environment import Action, State
from haunted.agents.reinforce import (
    ReinforceAgent,
    ReinforceHyperparameters,
)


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
