"""Reward decomposition and valid heuristic policy actions."""

import numpy as np
import pytest

from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.envs.rewards import compute_team_reward
from uav_swarm_defense.policies.base import create_policy


def test_reward_components_sum(easy_config: object) -> None:
    component = compute_team_reward(easy_config, 1, 1, 2, 0.1, 1, 1, 1)
    assert np.isclose(
        component.total,
        sum(component.to_dict()[key] for key in component.to_dict() if key != "total"),
    )


@pytest.mark.parametrize(
    "name",
    ["random", "nearest_attacker", "earliest_penetration", "reachability_greedy", "assignment"],
)
def test_heuristic_returns_valid_actions(easy_config: object, name: str) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    observations, _ = env.reset()
    actions = create_policy(name).act(env, observations, np.random.default_rng(1))
    assert actions.keys() == set(env.agents) or set(actions) == set(env.agents)
    assert all(env.action_space(agent).contains(action) for agent, action in actions.items())
