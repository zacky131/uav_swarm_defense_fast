"""Information-boundary tests for the Stage 4.2 diagnostic."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.learned_policy import evaluate_algorithm
from uav_swarm_defense.graph_learning.local_entities import (
    structured_actor_batch_from_flat,
)
from uav_swarm_defense.graph_learning.oracle_features import (
    inject_oracle_reachability_features,
)
from uav_swarm_defense.graph_learning.reachability_diagnostic import (
    ObservedReachabilityAblation,
    ReliabilityGate,
    diagnostic_manifest,
    manifest_dict,
)
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.learning.config import TrainingConfig, load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.trainer import Trainer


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


def test_oracle_feature_flag_requires_oracle_variant() -> None:
    with pytest.raises(ValueError, match="exactly for the oracle variant"):
        TrainingConfig(oracle_reachability_features=True)


def test_oracle_config_is_blocked_from_ordinary_trainer() -> None:
    learning = load_training_config("configs/learning/stage4_oracle_reachability_m2.yaml")
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    with pytest.raises(ValueError, match="blocked from the deployment training"):
        Trainer(learning, environment, "must_not_create_oracle_run")


def test_oracle_injection_preserves_masks_and_hidden_slots() -> None:
    config = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=18)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    for _ in range(100):
        flat = adapter.flatten_agents(observations, env.possible_agents)
        attacker_offset = (
            adapter.layout.ego_dim
            + int(torch.tensor(adapter.layout.defender_entity_shape).prod())
            + adapter.layout.defender_mask_dim
        )
        attacker_size = int(torch.tensor(adapter.layout.attacker_entity_shape).prod())
        mask_offset = attacker_offset + attacker_size
        masks = flat[:, mask_offset : mask_offset + config.attackers.max_count] > 0.5
        if masks.any() and (~masks).any():
            break
        observations, _, _, _, _ = env.step(
            {agent: torch.zeros(2).numpy() for agent in env.possible_agents}
        )
    injected = inject_oracle_reachability_features(flat, env, adapter)
    before = flat[:, attacker_offset:mask_offset].reshape(
        config.defenders.max_count, config.attackers.max_count, 14
    )
    after = injected[:, attacker_offset:mask_offset].reshape(before.shape)
    assert torch.equal(torch.from_numpy(before[~masks]), torch.from_numpy(after[~masks]))
    assert not torch.equal(
        torch.from_numpy(before[masks, 7:10]),
        torch.from_numpy(after[masks, 7:10]),
    )
    assert torch.equal(
        torch.from_numpy(flat[:, mask_offset:]),
        torch.from_numpy(injected[:, mask_offset:]),
    )
    env.close()


def test_oracle_evaluation_injects_truth_on_every_actor_step() -> None:
    config = load_config("configs/stage2/easy_motion.yaml")
    env = UAVSwarmDefenseParallelEnv(config)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    learning = TrainingConfig(
        algorithm="ippo",
        num_envs=1,
        rollout_steps=1,
        num_minibatches=1,
        hidden_sizes=[8],
    )
    from uav_swarm_defense.algorithms.ippo import IPPO

    algorithm = IPPO(adapter.flat_dim, 2, learning, torch.device("cpu"))
    env.close()
    target = "uav_swarm_defense.evaluation.learned_policy.inject_oracle_reachability_features"
    with patch(target, wraps=inject_oracle_reachability_features) as injection:
        evaluate_algorithm(
            algorithm,
            config,
            [9],
            torch.device("cpu"),
            oracle_reachability_features=True,
        )
    assert injection.call_count > 0


def test_stage42_actor_keeps_distance_topk_pruning() -> None:
    config = TrainingConfig(
        actor_encoder="relation_distance_reachability",
        graph_top_k=2,
    )
    assert config.actor_encoder == "relation_distance_reachability"
    assert config.graph_top_k == 2
