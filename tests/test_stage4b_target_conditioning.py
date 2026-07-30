"""Stage 4B actor-safe assignment conditioning tests."""

from __future__ import annotations

import numpy as np
import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.envs.sensing import SensingResult
from uav_swarm_defense.hierarchy.assignment_context import (
    assigned_target_indicator,
    build_assignment_context,
)
from uav_swarm_defense.hierarchy.target_conditioning import (
    TargetConditionedMotionPolicy,
)
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def _flat_observations() -> tuple[
    UAVSwarmDefenseParallelEnv,
    ObservationAdapter,
    torch.Tensor,
]:
    env = UAVSwarmDefenseParallelEnv("configs/stage4b/target_compliance_multi.yaml")
    observations, _ = env.reset(seed=4)
    adapter = ObservationAdapter(env.observation_space("defender_0"))
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    return env, adapter, flat


def test_single_defender_starts_at_arena_centerline() -> None:
    env, _adapter, _flat = _flat_observations()
    assert abs(float(env._state.defenders.positions[0, 1])) < 0.1
    env.close()


def test_assignment_context_shapes_and_indicator() -> None:
    env, _adapter, flat = _flat_observations()
    context = build_assignment_context(flat, torch.tensor([2]), 1, 6)
    assert context.target_relative_position.shape == (1, 2)
    assert context.target_relative_velocity.shape == (1, 2)
    assert context.target_distance.shape == (1,)
    assert context.features().shape == (1, 9)
    indicator = assigned_target_indicator(context, 6)
    assert indicator.shape == (1, 6)
    assert indicator.sum() == 1
    assert indicator[0, 2]
    env.close()


def test_hidden_attacker_cannot_be_assigned_or_change_context() -> None:
    env, adapter, _flat = _flat_observations()
    hidden = SensingResult(
        np.zeros((1, 6), bool),
        np.zeros((1, 6, 2), np.float32),
        np.zeros((1, 6, 2), np.float32),
        np.zeros((1, 6), np.float32),
        np.zeros((1, 6), np.float32),
    )
    before_observation = env._observation_builder.build(
        0,
        env._state,
        hidden,
        np.zeros((1, 1), bool),
    )
    env._state.attackers.positions[2] = (99.0, -39.0)
    env._state.attackers.velocities[2] = (-5.0, 4.0)
    after_observation = env._observation_builder.build(
        0,
        env._state,
        hidden,
        np.zeros((1, 1), bool),
    )
    before = torch.from_numpy(adapter.flatten(before_observation)).unsqueeze(0)
    after = torch.from_numpy(adapter.flatten(after_observation)).unsqueeze(0)
    first = build_assignment_context(before, torch.tensor([2]), 1, 6)
    second = build_assignment_context(after, torch.tensor([2]), 1, 6)
    assert not first.target_valid.item()
    assert not second.target_valid.item()
    assert torch.equal(first.features(), second.features())
    assert assigned_target_indicator(first, 6).sum() == 0
    env.close()


def test_visible_target_switch_changes_deterministic_action() -> None:
    env, _adapter, flat = _flat_observations()
    torch.manual_seed(8)
    policy = TargetConditionedMotionPolicy()
    base = torch.zeros(1, 2)
    first = build_assignment_context(flat, torch.tensor([0]), 1, 6)
    second = build_assignment_context(flat, torch.tensor([5]), 1, 6)
    first_action = policy(flat, first, base)
    second_action = policy(flat, second, base)
    assert not torch.equal(first_action, second_action)
    env.close()


def test_no_target_context_and_action_are_finite() -> None:
    env, _adapter, flat = _flat_observations()
    policy = TargetConditionedMotionPolicy()
    base = torch.tensor([[0.2, -0.1]])
    context = build_assignment_context(flat, torch.tensor([6]), 1, 6)
    action = policy(flat, context, base)
    assert context.no_target.item()
    assert not context.target_valid.item()
    assert torch.equal(action, base)
    assert torch.isfinite(context.features()).all()
    env.close()


def test_inactive_defender_and_terminated_target_are_invalid() -> None:
    env, adapter, _flat = _flat_observations()
    env._state.defenders.active_mask[0] = False
    inactive = torch.from_numpy(
        adapter.flatten(
            env._observation_builder.build(0, env._state, env._last_sensing, env._adjacency)
        )
    ).unsqueeze(0)
    assert not build_assignment_context(inactive, torch.tensor([0]), 1, 6).target_valid.item()
    env._state.defenders.active_mask[0] = True
    env._state.attackers.active_mask[0] = False
    env._refresh_perception()
    terminated = torch.from_numpy(adapter.flatten(env.observe()["defender_0"])).unsqueeze(0)
    assert not build_assignment_context(terminated, torch.tensor([0]), 1, 6).target_valid.item()
    env.close()


def test_noisy_context_uses_observed_track() -> None:
    environment = load_config("configs/stage4b/target_compliance_1v1.yaml")
    environment.sensor.position_noise_std = 2.0
    env = UAVSwarmDefenseParallelEnv(environment)
    observations, _ = env.reset(seed=55)
    adapter = ObservationAdapter(env.observation_space("defender_0"))
    flat = torch.from_numpy(adapter.flatten(observations["defender_0"])).unsqueeze(0)
    context = build_assignment_context(flat, torch.tensor([0]), 1, 1)
    observed = torch.from_numpy(observations["defender_0"]["attackers"][0, :2])
    assert torch.equal(context.target_relative_position[0], observed)
    env.close()
