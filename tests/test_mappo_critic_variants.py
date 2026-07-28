"""Controlled MAPPO centralized-critic diagnostics."""

import torch

from uav_swarm_defense.networks.mappo_critics import (
    EntityPooledCritic,
    NormalizedCentralizedCritic,
    TeamValueCritic,
)


def test_team_value_critic_shape_and_shared_broadcast() -> None:
    critic = TeamValueCritic(12, [16])
    states = torch.randn(3, 12)
    team_values = critic(states)
    broadcast = team_values[:, None].expand(-1, 4)
    assert team_values.shape == (3,)
    assert broadcast.shape == (3, 4)
    assert torch.equal(broadcast[:, 0], broadcast[:, 3])


def test_normalized_critic_statistics_save_load_and_freeze() -> None:
    critic = NormalizedCentralizedCritic(8, 3, [16])
    states = torch.randn(7, 8)
    ego = torch.randn(7, 3)
    critic.update_normalization(states, ego)
    saved = critic.state_dict()
    restored = NormalizedCentralizedCritic(8, 3, [16])
    restored.load_state_dict(saved)
    restored.eval()
    before = restored.normalizer.running_count.clone()
    expected = critic(states, ego)
    actual = restored(states, ego)
    assert torch.equal(saved["normalizer.running_mean"], restored.normalizer.running_mean)
    assert torch.equal(expected, actual)
    assert torch.equal(before, restored.normalizer.running_count)


def test_entity_pooled_critic_masks_and_permutation_invariance() -> None:
    critic = EntityPooledCritic(38, 3, 2, 1, [8, 8])
    state = torch.zeros(1, 38)
    defenders = state[:, :20].reshape(1, 2, 10)
    attackers = state[:, 20:30].reshape(1, 1, 10)
    defenders[:, 0, 0] = 0.25
    defenders[:, 0, 8] = 1.0
    defenders[:, 1, 0] = 0.75
    defenders[:, 1, 8] = 1.0
    attackers[:, 0, 1] = 0.5
    attackers[:, 0, 7] = 1.0
    ego = torch.randn(1, 3)
    original = critic(state, ego)

    permuted = state.clone()
    permuted[:, :20] = defenders.flip(1).reshape(1, 20)
    assert torch.allclose(original, critic(permuted, ego))

    masked_change = state.clone()
    masked_defenders = masked_change[:, :20].reshape(1, 2, 10)
    masked_defenders[:, 1, 8] = 0.0
    baseline = critic(masked_change, ego)
    masked_defenders[:, 1, :8] = 100.0
    assert torch.allclose(baseline, critic(masked_change, ego))
