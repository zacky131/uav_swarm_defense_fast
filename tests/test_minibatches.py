"""Deterministic minibatch ordering."""

import torch

from uav_swarm_defense.buffers.minibatches import shuffled_minibatches


def test_minibatch_order_is_seeded_and_complete() -> None:
    indexes = torch.arange(12)
    first = shuffled_minibatches(indexes, 3, 9)
    second = shuffled_minibatches(indexes, 3, 9)
    third = shuffled_minibatches(indexes, 3, 10)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    assert not all(torch.equal(a, b) for a, b in zip(first, third, strict=True))
    assert sorted(torch.cat(first).tolist()) == list(range(12))
