"""Explicit Stage 4.4 target, role, option, and metric tests."""

from __future__ import annotations

import numpy as np
import torch

from uav_swarm_defense.actions.parser import parse_actions
from uav_swarm_defense.algorithms.hierarchical_ppo import (
    HierarchicalPPO,
    HierarchicalPPOConfig,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.hierarchy.assignment_metrics import AssignmentMetrics
from uav_swarm_defense.hierarchy.controller import local_target_masks, role_masks
from uav_swarm_defense.hierarchy.option_gae import (
    compute_option_gae,
    discounted_option_reward,
)
from uav_swarm_defense.hierarchy.target_actor import HierarchicalActor, TargetActor
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def _observations() -> tuple[UAVSwarmDefenseParallelEnv, dict[str, dict[str, object]]]:
    config = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    config.action.profile = "hierarchical"
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=7200)
    return env, observations


def test_high_level_target_mask_and_no_target_option() -> None:
    env, observations = _observations()
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    masks = torch.from_numpy(local_target_masks(observations, env.possible_agents))
    actor = TargetActor(
        env.config.defenders.max_count,
        env.config.attackers.max_count,
    )
    logits = actor(flat, masks)
    assert logits.shape[-1] == env.config.attackers.max_count + 1
    assert torch.isfinite(logits[:, -1]).all()
    assert torch.isneginf(logits[:, :-1][~masks[:, :-1]]).all()
    env.close()


def test_hidden_attacker_cannot_be_assigned() -> None:
    env, observations = _observations()
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    targets = torch.zeros(
        len(env.possible_agents),
        env.config.attackers.max_count + 1,
        dtype=torch.bool,
    )
    targets[:, -1] = True
    roles = torch.from_numpy(role_masks(env.active_defender_mask()))
    actor = HierarchicalActor(
        env.config.defenders.max_count,
        env.config.attackers.max_count,
    )
    for _ in range(10):
        actions = actor.act(flat, targets, roles)
        assert torch.all(actions.targets == env.config.attackers.max_count)
    env.close()


def test_hierarchical_action_profile_carries_role_and_target() -> None:
    env, _ = _observations()
    actions = {
        agent: {
            "motion": np.zeros(2, np.float32),
            "deployment": 0,
            "target": env.config.attackers.max_count,
            "role": 1,
        }
        for agent in env.possible_agents
    }
    parsed = parse_actions(actions, env.possible_agents, env.config, env._state)
    assert np.all(parsed.target == -1)
    assert np.all(parsed.role == 1)
    assert all(env.action_space(agent).contains(action) for agent, action in actions.items())
    env.close()


def test_option_level_reward_accumulation() -> None:
    rewards = torch.tensor([[1.0], [2.0], [4.0]])
    result = discounted_option_reward(rewards, gamma=0.5)
    assert torch.allclose(result, torch.tensor([3.0]))


def test_option_level_gae_termination_stops_trace() -> None:
    rewards = torch.tensor([[[1.0]], [[2.0]]])
    zeros = torch.zeros_like(rewards)
    terminations = zeros.clone()
    terminations[0] = 1.0
    advantages, _ = compute_option_gae(
        rewards,
        zeros,
        terminations,
        zeros,
        torch.ones_like(rewards),
        torch.ones_like(rewards),
        torch.zeros(1, 1),
        gamma=0.9,
        gae_lambda=0.95,
    )
    assert advantages[0].item() == 1.0
    assert advantages[1].item() == 2.0


def test_option_level_gae_truncation_bootstraps_without_trace() -> None:
    rewards = torch.tensor([[[1.0]], [[2.0]]])
    zeros = torch.zeros_like(rewards)
    truncations = zeros.clone()
    truncations[0] = 1.0
    truncation_values = zeros.clone()
    truncation_values[0] = 5.0
    advantages, _ = compute_option_gae(
        rewards,
        zeros,
        zeros,
        truncations,
        torch.ones_like(rewards),
        torch.ones_like(rewards),
        torch.zeros(1, 1),
        gamma=0.9,
        gae_lambda=0.95,
        truncation_values=truncation_values,
    )
    assert torch.allclose(advantages[0], torch.tensor([[5.5]]))
    assert advantages[1].item() == 2.0


def test_role_and_target_checkpoint_round_trip() -> None:
    config = HierarchicalPPOConfig(seed=4)
    source = HierarchicalPPO(5, 24, config, torch.device("cpu"))
    checkpoint = source.checkpoint()
    restored = HierarchicalPPO(5, 24, config, torch.device("cpu"))
    restored.load_checkpoint(checkpoint)
    for expected, actual in zip(
        source.actor.parameters(),
        restored.actor.parameters(),
        strict=True,
    ):
        assert torch.equal(expected, actual)


def test_assignment_switch_and_duplicate_counters() -> None:
    metrics = AssignmentMetrics()
    active = np.asarray([True, True, True])
    urgent = np.asarray([True, True])
    metrics.observe(
        np.asarray([0, 0, -1]),
        np.asarray([1, 2, 1]),
        active,
        urgent,
        0.2,
    )
    metrics.observe(
        np.asarray([1, 0, -1]),
        np.asarray([2, 2, 1]),
        active,
        urgent,
        0.2,
    )
    result = metrics.to_dict(0.2)
    assert result["duplicate_assignment_steps"] == 1
    assert result["duplicate_assignments"] == 1
    assert result["target_changes"] == 1
    assert result["role_changes"] == 1
    assert result["unassigned_urgent_attacker_steps"] == 1
