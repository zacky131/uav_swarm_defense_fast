"""Observable fusion and one-to-one Hungarian allocation tests."""

from __future__ import annotations

import copy

import numpy as np
import torch

from uav_swarm_defense.allocation.hungarian_observable import (
    ObservableHungarianAllocator,
    ObservableHungarianConfig,
)
from uav_swarm_defense.allocation.observable_tracks import (
    fuse_observable_tracks,
)
from uav_swarm_defense.allocation.projection import (
    allocation_mask,
    hard_project,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.hierarchy.assignment_context import build_assignment_context
from uav_swarm_defense.hierarchy.target_conditioning import TargetRelationMotionPolicy
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def _observations():
    config = load_config("configs/stage4b/hungarian_teacher_curriculum.yaml")
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=8500)
    return env, observations


def test_hidden_targets_are_excluded_and_hidden_truth_is_irrelevant() -> None:
    env, observations = _observations()
    state = fuse_observable_tracks(
        observations,
        env.possible_agents,
        env.config,
    )
    hidden = ~state.threats.valid_mask
    assert torch.count_nonzero(state.threats.features[hidden]) == 0
    changed = copy.deepcopy(observations)
    # Local observations are unchanged when inaccessible simulator truth moves.
    env._state.attackers.positions[hidden.numpy()] += 1000.0
    repeated = fuse_observable_tracks(
        changed,
        env.possible_agents,
        env.config,
    )
    assert torch.equal(state.threats.features, repeated.threats.features)
    env.close()


def test_communication_mask_removes_sources_and_is_deterministic() -> None:
    env, observations = _observations()
    communication = np.asarray([True, False, True, False])
    first = fuse_observable_tracks(
        observations,
        env.possible_agents,
        env.config,
        communication_mask=communication,
    )
    second = fuse_observable_tracks(
        observations,
        env.possible_agents,
        env.config,
        communication_mask=communication,
    )
    assert torch.equal(first.threats.features, second.threats.features)
    assert not first.threats.source_mask[:, 1].any()
    assert not first.threats.source_mask[:, 3].any()
    assert torch.all((first.threats.confidence >= 0) & (first.threats.confidence <= 1))
    assert torch.all((first.threats.age >= 0) & (first.threats.age <= 1))
    env.close()


def test_private_dummies_and_inactive_rows() -> None:
    env, observations = _observations()
    observations["defender_2"]["ego"][8] = 0.0
    state = fuse_observable_tracks(
        observations,
        env.possible_agents,
        env.config,
    )
    mask = allocation_mask(state)
    defenders = env.config.defenders.max_count
    threats = env.config.attackers.max_count
    assert mask.shape == (defenders, threats + defenders)
    assert mask[2].sum() == 1
    assert mask[2, threats + 2]
    assert not mask[:, threats:][~torch.eye(defenders, dtype=torch.bool)].any()
    env.close()


def test_hard_projection_is_one_to_one_and_masks_invalid_targets() -> None:
    env, observations = _observations()
    state = fuse_observable_tracks(
        observations,
        env.possible_agents,
        env.config,
    )
    mask = allocation_mask(state)
    scores = torch.zeros_like(mask, dtype=torch.float32)
    scores[:, 0] = 10.0
    result = hard_project(scores, mask, env.config.attackers.max_count)
    real = result.targets[result.targets >= 0]
    assert torch.unique(real).numel() == real.numel()
    assert torch.all(result.matrix.sum(dim=-1) == 1)
    assert torch.all(mask[result.matrix])
    env.close()


def test_zero_threats_remains_finite_and_uses_private_dummies() -> None:
    env, observations = _observations()
    for observation in observations.values():
        observation["attacker_mask"].fill(0)
        observation["attackers"].fill(0)
    state = fuse_observable_tracks(
        observations,
        env.possible_agents,
        env.config,
    )
    allocator = ObservableHungarianAllocator(ObservableHungarianConfig())
    result = allocator.select(state, 0)
    assert torch.all(result.targets == -1)
    assert np.isfinite(result.projection_cost)
    env.close()


def test_hungarian_minimum_dwell_and_hysteresis() -> None:
    env, observations = _observations()
    state = fuse_observable_tracks(
        observations,
        env.possible_agents,
        env.config,
    )
    allocator = ObservableHungarianAllocator(
        ObservableHungarianConfig(
            minimum_dwell_steps=20,
            maximum_dwell_steps=100,
            urgency_override=1.0,
            hysteresis=10.0,
        )
    )
    first = allocator.select(state, 0)
    repeated = allocator.select(state, 10)
    assert torch.equal(first.targets, repeated.targets)
    env.close()


def test_target_conditioned_relation_integration() -> None:
    env = UAVSwarmDefenseParallelEnv("configs/stage4b/target_compliance_multi.yaml")
    observations, _ = env.reset(seed=9)
    adapter = ObservationAdapter(env.observation_space("defender_0"))
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    context = build_assignment_context(flat, torch.tensor([0]), 1, 6)
    for use_target_latent in (False, True):
        policy = TargetRelationMotionPolicy(
            1,
            6,
            hidden_size=16,
            use_target_latent=use_target_latent,
        )
        base = torch.zeros(1, 2)
        action = policy(flat, context, base)
        direction = policy.desired_direction(flat, context, base)
        loss = policy.alignment_loss(flat, context, base)
        assert action.shape == (1, 2)
        assert direction.shape == (1, 2)
        assert torch.isfinite(action).all()
        assert torch.isfinite(direction).all()
        assert torch.isfinite(loss)
        assert float(loss.detach()) >= 0.0
    env.close()
