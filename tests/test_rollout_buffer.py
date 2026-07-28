"""Rollout insertion, GAE, masking, and flattening."""

import torch

from uav_swarm_defense.buffers.rollout_buffer import RolloutBuffer


def test_rollout_buffer_insertion_and_active_flattening() -> None:
    buffer = RolloutBuffer(2, 1, 2, 3, 1, 4, 2)
    for _ in range(2):
        buffer.add(
            torch.zeros(1, 2, 3),
            torch.zeros(1, 2, 1),
            torch.zeros(1, 4),
            torch.zeros(1, 2, 2),
            torch.zeros(1, 2, 2),
            torch.zeros(1, 2),
            torch.zeros(1, 2),
            torch.ones(1, 2),
            torch.zeros(1, 2),
            torch.zeros(1, 2),
            torch.tensor([[1.0, 0.0]]),
        )
    buffer.finish(torch.zeros(1, 2), 0.99, 0.95, False)
    batches = buffer.minibatches(1, 4)
    assert buffer.position == 2
    assert batches[0].observations.shape == (2, 3)
    assert batches[0].pre_tanh_actions.shape == (2, 2)
    assert torch.all(batches[0].active_masks == 1)
    assert buffer.diagnostics()["active_fraction"] == 0.5
