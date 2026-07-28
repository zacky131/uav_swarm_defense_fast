"""Actor and critic loss masking behavior."""

import torch

from uav_swarm_defense.algorithms.ppo_losses import clipped_value_loss, policy_loss


def test_inactive_extreme_sample_does_not_change_losses() -> None:
    masks = torch.tensor([1.0, 0.0])
    base = policy_loss(
        torch.tensor([0.1, 100.0]),
        torch.zeros(2),
        torch.tensor([1.0, 1000.0]),
        masks,
        0.2,
    )[0]
    reference = policy_loss(
        torch.tensor([0.1]),
        torch.zeros(1),
        torch.tensor([1.0]),
        torch.ones(1),
        0.2,
    )[0]
    assert torch.equal(base, reference)
    masked_value = clipped_value_loss(
        torch.tensor([1.0, 1000.0]),
        torch.zeros(2),
        torch.zeros(2),
        masks,
        0.2,
    )
    reference_value = clipped_value_loss(
        torch.tensor([1.0]), torch.zeros(1), torch.zeros(1), torch.ones(1), 0.2
    )
    assert torch.equal(masked_value, reference_value)
