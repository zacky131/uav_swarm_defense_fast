"""Information-boundary tests for the Stage 4.2 diagnostic."""

from __future__ import annotations

import pytest
import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph_learning.local_entities import (
    structured_actor_batch_from_flat,
)
from uav_swarm_defense.graph_learning.reachability_diagnostic import (
    ObservedReachabilityAblation,
    ReliabilityGate,
    diagnostic_manifest,
    manifest_dict,
)
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def test_observed_reachability_uses_only_local_tracks() -> None:
    config = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=18)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    batch = structured_actor_batch_from_flat(flat, 4, 20)
    module = ObservedReachabilityAblation(
        GraphFeatureSpec.from_environment(config),
        "observed",
    )
    before = module(batch)
    env._state.attackers.positions += 10_000.0
    after = module(batch)
    assert torch.equal(before, after)
    env.close()


def test_oracle_diagnostic_is_blocked_from_deployment_mode() -> None:
    with pytest.raises(ValueError, match="blocked from deployment"):
        diagnostic_manifest("oracle", deployment_mode=True)


def test_oracle_feature_flag_appears_in_manifest() -> None:
    manifest = manifest_dict(diagnostic_manifest("oracle", deployment_mode=False))
    assert manifest["oracle_features"] is True
    assert manifest["deployment_allowed"] is False
    assert manifest["source"] == "ground_truth_simulator_state"


def test_reliability_gating_remains_finite() -> None:
    gate = ReliabilityGate()
    result = gate(
        torch.tensor([1e20, -1e20]),
        torch.tensor([-1e20, 1e20]),
        torch.tensor([[1e20], [-1e20]]),
    )
    assert torch.isfinite(result).all()


def test_reliability_gating_backward_has_no_inplace_version_error() -> None:
    gate = ReliabilityGate()
    confidence = torch.rand(2, 3)
    age = torch.rand(2, 3)
    message = torch.rand(2, 3, 1, requires_grad=True)
    result = gate(confidence, age, message)
    result.square().mean().backward()
    assert message.grad is not None
    assert torch.isfinite(message.grad).all()


def test_oracle_feature_flag_is_blocked_from_training_manifest() -> None:
    with pytest.raises(ValueError, match="diagnostic-only"):
        TrainingConfig(oracle_reachability_features=True)


def test_stage42_actor_keeps_distance_topk_pruning() -> None:
    config = TrainingConfig(
        actor_encoder="relation_distance_reachability",
        graph_top_k=2,
    )
    assert config.actor_encoder == "relation_distance_reachability"
    assert config.graph_top_k == 2
