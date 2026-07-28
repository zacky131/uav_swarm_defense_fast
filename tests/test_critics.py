"""Local and centralized critic shape and conditioning tests."""

import torch

from uav_swarm_defense.networks.centralized_critic import CentralizedCritic
from uav_swarm_defense.networks.local_critic import LocalCritic


def test_critic_shapes_and_agent_conditioning() -> None:
    local = LocalCritic(10, [16])
    central = CentralizedCritic(20, 4, [16])
    assert local(torch.zeros(6, 10)).shape == (6,)
    state = torch.zeros(2, 3, 20)
    ego = torch.zeros(2, 3, 4)
    ego[:, 1, 0] = 1.0
    values = central(state, ego)
    assert values.shape == (2, 3)
    assert not torch.equal(values[:, 0], values[:, 1])
