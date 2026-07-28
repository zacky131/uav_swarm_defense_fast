"""Shared actor interface tests."""

import torch

from uav_swarm_defense.networks.actor import SharedActor


def test_actor_output_shapes_and_determinism() -> None:
    actor = SharedActor(10, 2, [16, 16])
    observations = torch.randn(7, 10)
    actions, log_probs, entropy, latent = actor.sample(observations)
    assert actions.shape == latent.shape == (7, 2)
    assert log_probs.shape == entropy.shape == (7,)
    assert torch.equal(actor.deterministic(observations), actor.deterministic(observations))
