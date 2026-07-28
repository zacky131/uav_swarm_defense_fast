"""Hand-calculated GAE and boundary semantics."""

import torch

from uav_swarm_defense.algorithms.gae import compute_gae


def test_gae_matches_hand_calculation() -> None:
    rewards = torch.tensor([[[1.0]], [[2.0]]])
    values = torch.tensor([[[0.5]], [[1.0]]])
    zeros = torch.zeros_like(rewards)
    masks = torch.ones_like(rewards)
    advantages, returns = compute_gae(
        rewards, values, zeros, zeros, masks, torch.tensor([[1.5]]), 0.9, 0.8
    )
    final_advantage = 2.0 + 0.9 * 1.5 - 1.0
    first_advantage = 1.0 + 0.9 * 1.0 - 0.5 + 0.9 * 0.8 * final_advantage
    assert torch.allclose(advantages[:, 0, 0], torch.tensor([first_advantage, final_advantage]))
    assert torch.allclose(returns, advantages + values)


def test_termination_zero_bootstrap_and_truncation_bootstraps() -> None:
    reward = torch.tensor([[[1.0]]])
    value = torch.tensor([[[0.5]]])
    mask = torch.ones_like(reward)
    terminated_advantage, _ = compute_gae(
        reward, value, mask, torch.zeros_like(mask), mask, torch.tensor([[9.0]]), 0.9, 1.0
    )
    truncated_advantage, _ = compute_gae(
        reward,
        value,
        torch.zeros_like(mask),
        mask,
        mask,
        torch.tensor([[0.0]]),
        0.9,
        1.0,
        torch.tensor([[[2.0]]]),
    )
    assert terminated_advantage.item() == 0.5
    assert torch.isclose(truncated_advantage, torch.tensor([[[2.3]]])).all()


def test_active_masks_exclude_and_normalize_only_valid_samples() -> None:
    rewards = torch.ones(2, 1, 2)
    values = torch.zeros_like(rewards)
    boundaries = torch.zeros_like(rewards)
    masks = torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]]])
    advantages, returns = compute_gae(
        rewards,
        values,
        boundaries,
        boundaries,
        masks,
        torch.zeros(1, 2),
        0.99,
        0.95,
        normalize=True,
    )
    assert torch.all(advantages[..., 1] == 0)
    assert torch.all(returns[..., 1] == 0)
    assert torch.isclose(advantages[..., 0].mean(), torch.tensor(0.0), atol=1e-6)
