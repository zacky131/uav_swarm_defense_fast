"""Mixed-environment termination and time-limit regression."""

import torch

from uav_swarm_defense.algorithms.gae import compute_gae


def test_mixed_termination_truncation_has_no_cross_episode_leakage() -> None:
    rewards = torch.ones(1, 2, 1)
    values = torch.zeros_like(rewards)
    terminations = torch.tensor([[[1.0], [0.0]]])
    truncations = torch.tensor([[[0.0], [1.0]]])
    advantages, _returns = compute_gae(
        rewards,
        values,
        terminations,
        truncations,
        torch.ones_like(rewards),
        torch.tensor([[99.0], [99.0]]),
        0.5,
        1.0,
        torch.tensor([[[7.0], [3.0]]]),
    )
    assert advantages[0, 0, 0] == 1.0
    assert advantages[0, 1, 0] == 2.5
