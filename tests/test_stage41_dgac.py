"""Distance Graph Actor-Critic construction and launch guards."""

from __future__ import annotations

from pathlib import Path

import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.learning.checkpointing import make_checkpoint, save_checkpoint
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.trainer import build_algorithm
from uav_swarm_defense.networks.graph_critic import GraphTeamCritic
from uav_swarm_defense.networks.relation_actor import RelationActorEncoder


def _build() -> tuple[object, object, object]:
    config = load_training_config("configs/learning/stage4_distance_graph_actor_critic.yaml")
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    algorithm = build_algorithm(
        config,
        adapter.flat_dim,
        env.state().shape[0],
        adapter.layout.ego_dim,
        torch.device("cpu"),
        environment.defenders.max_count,
        environment.attackers.max_count,
        environment,
    )
    env.close()
    return algorithm, config, environment


def test_distance_actor_graph_critic_construction() -> None:
    algorithm, _, _ = _build()
    assert isinstance(algorithm.actor.encoder, RelationActorEncoder)
    assert algorithm.actor.encoder.relation == "relation_distance"
    assert isinstance(algorithm.critic, GraphTeamCritic)


def test_dac_checkpoint_round_trip(tmp_path: Path) -> None:
    algorithm, config, environment = _build()
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    checkpoint = make_checkpoint(
        algorithm,
        7,
        config,
        environment,
        adapter.layout.to_dict(),
        0.0,
    )
    path = tmp_path / "dac.pt"
    save_checkpoint(path, checkpoint)
    restored, data = restore_algorithm(path, torch.device("cpu"))
    assert data["graph_schema"]["actor_model_type"] == "relation_distance"
    assert data["graph_schema"]["critic_model_type"] == "graph_team_value"
    for expected, actual in zip(
        algorithm.actor.parameters(), restored.actor.parameters(), strict=True
    ):
        assert torch.equal(expected, actual)
    env.close()


def test_dac_five_seed_launcher_generation() -> None:
    source = Path("scripts/run_stage41_matrix.py").read_text(encoding="utf-8")
    assert '"dac": range(5)' in source
    assert "200_000" in source
    assert "500_000" in source
    assert "--execute" in source
