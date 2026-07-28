"""PPO ratio, clipping, value clipping, and masking tests."""

import torch

from uav_swarm_defense.algorithms.ppo_losses import clipped_value_loss, policy_loss


def test_ppo_unchanged_ratio_and_policy_clipping() -> None:
    old = torch.zeros(2)
    advantages = torch.tensor([1.0, -1.0])
    masks = torch.ones(2)
    loss, kl, _old_kl, fraction = policy_loss(old, old, advantages, masks, 0.2)
    assert loss == 0
    assert kl == 0
    assert fraction == 0
    changed = torch.log(torch.tensor([2.0, 0.5]))
    clipped_loss, _kl, _old_kl, clipped_fraction = policy_loss(changed, old, advantages, masks, 0.2)
    assert torch.isclose(clipped_loss, torch.tensor(-0.2))
    assert clipped_fraction == 1


def test_value_clipping_and_active_mask() -> None:
    new = torch.tensor([2.0, 100.0])
    old = torch.zeros(2)
    returns = torch.ones(2)
    mask = torch.tensor([1.0, 0.0])
    clipped = clipped_value_loss(new, old, returns, mask, 0.2)
    plain = clipped_value_loss(new, old, returns, mask, None)
    assert clipped >= plain
