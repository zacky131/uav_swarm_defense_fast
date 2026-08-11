"""Stage 3 graph PPO and capacity-invariant checkpoint behavior."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
import torch

import uav_swarm_defense.learning.compatibility as compatibility_module
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.learning.checkpointing import make_checkpoint, save_checkpoint
from uav_swarm_defense.learning.compatibility import validate_checkpoint_environment
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.trainer import Trainer, build_algorithm


def _learning(
    actor: str = "relation_reachability_topk",
    critic: str = "graph_team_value",
) -> TrainingConfig:
    return TrainingConfig(
        algorithm="mappo",
        actor_encoder=actor,
        critic_encoder=critic,
        critic_variant="team_value",
        hidden_sizes=[16],
        actor_head_hidden_sizes=[16],
        graph_embedding_dim=16,
        graph_attention_heads=4,
        num_envs=1,
        rollout_steps=2,
        num_minibatches=1,
        update_epochs=1,
        tensorboard=False,
        device="cpu",
    )


def _checkpoint(tmp_path: Path, critic: str = "graph_team_value") -> Path:
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    algorithm = build_algorithm(
        _learning(critic=critic),
        adapter.flat_dim,
        env.state().shape[0],
        adapter.layout.ego_dim,
        torch.device("cpu"),
        environment.defenders.max_count,
        environment.attackers.max_count,
        environment,
    )
    checkpoint = make_checkpoint(
        algorithm,
        10,
        algorithm.config,
        environment,
        adapter.layout.to_dict(),
        0.2,
    )
    destination = tmp_path / "graph.pt"
    save_checkpoint(destination, checkpoint)
    env.close()
    return destination


def test_graph_actor_only_restore_ignores_flat_training_critic_capacity(
    tmp_path: Path,
) -> None:
    path = _checkpoint(tmp_path, critic="m2_team_value")
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    environment.defenders.max_count = 6
    environment.defenders.initial_active_count = 6
    environment.attackers.max_count = 30
    algorithm, _checkpoint_data = restore_algorithm(
        path,
        torch.device("cpu"),
        environment,
        actor_only=True,
    )
    env = UAVSwarmDefenseParallelEnv(environment)
    observations, _ = env.reset(seed=10)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    actions = algorithm.actor.deterministic(
        torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    )
    assert actions.shape == (6, 2)
    assert torch.isfinite(actions).all()
    env.close()


@pytest.mark.parametrize("defenders,attackers", [(4, 20), (6, 30), (8, 40)])
def test_graph_checkpoint_roundtrip_across_capacities(
    tmp_path: Path, defenders: int, attackers: int
) -> None:
    path = _checkpoint(tmp_path)
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    environment.defenders.max_count = defenders
    environment.defenders.initial_active_count = defenders
    environment.attackers.max_count = attackers
    environment.communication.top_k = min(3, defenders - 1)
    algorithm, checkpoint = restore_algorithm(path, torch.device("cpu"), environment)
    env = UAVSwarmDefenseParallelEnv(environment)
    observations, _ = env.reset(seed=8)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    first = algorithm.actor.deterministic(flat)
    second = algorithm.actor.deterministic(flat)
    assert first.shape == (defenders, 2)
    assert torch.equal(first, second)
    assert checkpoint["schema_version"] == "3.0"
    env.close()


def test_incompatible_graph_feature_schema_is_rejected(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["graph_schema"]["node_feature_dimensions"]["attacker_local"] = 99
    save_checkpoint(path, checkpoint)
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    with pytest.raises(ValueError, match="feature schema mismatch"):
        validate_checkpoint_environment(
            checkpoint,
            environment,
            adapter,
            env.action_space(env.possible_agents[0]),
        )
    env.close()


def test_incompatible_graph_normalization_schema_is_rejected(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["graph_schema"]["normalization_definitions"]["positions"] = "changed"
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    with pytest.raises(ValueError, match="normalization_definitions"):
        validate_checkpoint_environment(
            checkpoint,
            environment,
            adapter,
            env.action_space(env.possible_agents[0]),
        )
    env.close()


def test_graph_schema_allows_declared_dynamics_ood_reference_values(
    tmp_path: Path,
) -> None:
    path = _checkpoint(tmp_path)
    checkpoint = torch.load(path, weights_only=False)
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    environment.defenders.max_speed *= 0.9
    environment.attackers.max_speed *= 1.1
    environment.defenders.capture_radius *= 0.8
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    validate_checkpoint_environment(
        checkpoint,
        environment,
        adapter,
        env.action_space(env.possible_agents[0]),
    )
    env.close()


def test_stage3_prerelease_checkpoint_is_accepted_by_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint(tmp_path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["package_version"] = "0.2.2"
    monkeypatch.setattr(compatibility_module, "__version__", "0.3.0")
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    validate_checkpoint_environment(
        checkpoint,
        environment,
        adapter,
        env.action_space(env.possible_agents[0]),
    )
    env.close()


def test_frozen_stage3_checkpoint_is_accepted_by_stage4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint(tmp_path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["package_version"] = "0.3.0"
    monkeypatch.setattr(compatibility_module, "__version__", "0.4.0")
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    validate_checkpoint_environment(
        checkpoint,
        environment,
        adapter,
        env.action_space(env.possible_agents[0]),
    )
    env.close()


def test_frozen_stage3_prerelease_checkpoint_is_accepted_by_stage4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint(tmp_path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["package_version"] = "0.2.2"
    monkeypatch.setattr(compatibility_module, "__version__", "0.4.0")
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    validate_checkpoint_environment(
        checkpoint,
        environment,
        adapter,
        env.action_space(env.possible_agents[0]),
    )
    env.close()


def test_global_graph_critic_can_use_full_state_but_actor_interface_cannot() -> None:
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    observations, _ = env.reset(seed=9)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    learning = _learning()
    algorithm = build_algorithm(
        learning,
        adapter.flat_dim,
        env.state().shape[0],
        14,
        torch.device("cpu"),
        4,
        20,
        environment,
    )
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    state = torch.from_numpy(env.state()).unsqueeze(0)
    actor_parameters = (
        tuple(algorithm.actor.forward.__annotations__)
        if hasattr(algorithm.actor, "forward")
        else ()
    )
    assert "states" not in actor_parameters
    assert algorithm.critic(state).shape == (1,)
    assert torch.isfinite(algorithm.actor.deterministic(flat)).all()
    env.close()


def test_graph_ppo_update_is_finite(tmp_path: Path) -> None:
    validation = tmp_path / "validation.json"
    final_test = tmp_path / "test.json"
    validation.write_text("[901]", encoding="utf-8")
    final_test.write_text("[902]", encoding="utf-8")
    learning = _learning().model_copy(
        update={
            "total_environment_steps": 2,
            "evaluation_interval": 2,
            "checkpoint_interval": 2,
            "evaluation_episodes": 1,
            "validation_seed_file": str(validation),
            "final_test_seed_file": str(final_test),
            "run_root": str(tmp_path),
        }
    )
    Trainer(
        learning,
        load_config("configs/stage2/fixed_team_multi_wave.yaml"),
        "graph_smoke",
    ).train()
    with (tmp_path / "graph_smoke/training_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        row = next(csv.DictReader(stream))
    for key in (
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "actor_gradient_norm",
        "critic_gradient_norm",
    ):
        assert math.isfinite(float(row[key]))
