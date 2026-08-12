"""Regression tests for k=1 OOD and strict-local KBS workflows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.kbs.final_two_issues_common import complete_or_absent
from scripts.kbs.train_strict_local import command
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.envs.sensing import SensingResult
from uav_swarm_defense.learning.checkpointing import (
    load_checkpoint,
    make_checkpoint,
    save_checkpoint,
)
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.trainer import build_algorithm
from uav_swarm_defense.observations.builder import ObservationBuilder

ROOT = Path(__file__).resolve().parents[1]


def _without_strict_flag(path: str) -> dict[str, object]:
    payload = load_config(ROOT / path).model_dump(mode="json")
    payload["observation"]["strict_local_actor"] = False  # type: ignore[index]
    return payload


def test_strict_local_configs_change_only_actor_information() -> None:
    canonical_learning = load_training_config(ROOT / "configs/kbs/topk_k1.yaml")
    strict_learning = load_training_config(ROOT / "configs/kbs_strict_local_k1.yaml")
    assert strict_learning == canonical_learning
    assert strict_learning.graph_top_k == 1
    assert _without_strict_flag("configs/kbs/strict_local_bridge.yaml") == load_config(
        ROOT / "configs/stage2/fixed_layout_mixed_curriculum.yaml"
    ).model_dump(mode="json")
    assert _without_strict_flag("configs/kbs/strict_local_final.yaml") == load_config(
        ROOT / "configs/stage2/fixed_team_multi_wave.yaml"
    ).model_dump(mode="json")


def _controlled_observations() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    normal_config = load_config(ROOT / "configs/stage2/fixed_team_multi_wave.yaml")
    strict_config = load_config(ROOT / "configs/kbs/strict_local_final.yaml")
    env = UAVSwarmDefenseParallelEnv(normal_config)
    env.reset(seed=42)
    state = env._state
    state.current_step = 71
    state.next_spawn_index = 7
    state.total_interceptions = 3
    state.total_penetrations = 2
    state.defenders.positions[:] = np.asarray(
        [[0.0, 0.0], [10.0, 0.0], [80.0, 0.0], [90.0, 0.0]], np.float32
    )
    state.defenders.velocities[:] = 0.0
    state.defenders.active_mask[:] = True
    state.defenders.alive_mask[:] = True
    state.defenders.assigned_target[:] = 0
    state.defenders.role[:] = 2
    state.attackers.active_mask[:] = False
    state.attackers.active_mask[0] = True
    state.attackers.positions[0] = [20.0, 5.0]
    state.attackers.velocities[0] = [-4.0, 0.0]
    state.attackers.group_id[0] = 7
    defenders, attackers = normal_config.defenders.max_count, normal_config.attackers.max_count
    visibility = np.zeros((defenders, attackers), bool)
    relative_position = np.zeros((defenders, attackers, 2), np.float32)
    relative_velocity = np.zeros((defenders, attackers, 2), np.float32)
    confidence = np.zeros((defenders, attackers), np.float32)
    age = np.zeros((defenders, attackers), np.float32)
    visibility[0, 0] = True
    relative_position[0, 0] = [20.0, 5.0]
    relative_velocity[0, 0] = [-4.0, 0.0]
    confidence[0, 0] = 0.8
    sensing = SensingResult(visibility, relative_position, relative_velocity, confidence, age)
    adjacency = np.zeros((defenders, defenders), bool)
    adjacency[0, 2] = True
    normal = ObservationBuilder(normal_config).build(0, state, sensing, adjacency)
    strict = ObservationBuilder(strict_config).build(0, state, sensing, adjacency)
    env.close()
    return normal, strict


def test_strict_local_removes_global_and_communication_only_fields() -> None:
    normal, strict = _controlled_observations()
    np.testing.assert_array_equal(strict["ego"][12:14], np.zeros(2))
    np.testing.assert_array_equal(strict["defenders"][:, 9:11], np.zeros((4, 2)))
    np.testing.assert_array_equal(strict["attackers"][:, 12], np.zeros(20))
    np.testing.assert_array_equal(strict["base_summary"][1:4], np.zeros(3))
    assert normal["defender_mask"][2] == 1
    assert strict["defender_mask"][2] == 0
    assert strict["defender_mask"][1] == 1


def test_strict_local_retains_ego_local_geometry_and_masks() -> None:
    normal, strict = _controlled_observations()
    assert strict["ego"].shape == normal["ego"].shape == (14,)
    assert strict["defenders"].shape == normal["defenders"].shape == (4, 12)
    assert strict["attackers"].shape == normal["attackers"].shape == (20, 14)
    assert strict["base_summary"].shape == normal["base_summary"].shape == (6,)
    assert np.any(strict["ego"][:12] != 0)
    assert strict["attacker_mask"][0] == 1
    assert strict["attackers"][0, 0] != 0
    assert strict["attackers"][0, 4] > 0
    assert np.isfinite(strict["attackers"]).all()
    assert strict["base_summary"][0] > 0
    assert strict["base_summary"][4] > 0


def test_strict_local_actor_forward_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    environment = load_config(ROOT / "configs/kbs/strict_local_final.yaml")
    learning = load_training_config(ROOT / "configs/kbs_strict_local_k1.yaml")
    learning.device = "cpu"
    env = UAVSwarmDefenseParallelEnv(environment)
    observations, _ = env.reset(seed=19)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    algorithm = build_algorithm(
        learning,
        adapter.flat_dim,
        env.state().shape[0],
        adapter.layout.ego_dim,
        torch.device("cpu"),
        environment.defenders.max_count,
        environment.attackers.max_count,
        environment,
    )
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    actions = algorithm.actor.deterministic(flat)
    assert actions.shape == (4, 2)
    assert torch.isfinite(actions).all()
    checkpoint = make_checkpoint(
        algorithm,
        16,
        learning,
        environment,
        adapter.layout.to_dict(),
        0.0,
    )
    destination = tmp_path / "strict_local.pt"
    save_checkpoint(destination, checkpoint)
    restored = load_checkpoint(destination, "cpu")
    assert restored["learning_config"]["graph_top_k"] == 1
    assert restored["environment_config"]["observation"]["strict_local_actor"]
    assert set(restored["actor_state_dict"]) == set(checkpoint["actor_state_dict"])
    env.close()


def test_strict_local_training_commands_are_foreground_and_two_phase() -> None:
    bridge = command(3, "bridge")
    final = command(3, "final")
    assert "200000" in bridge
    assert "500000" in final
    assert "--initialize-from" in final
    assert "--transfer-mode" in final
    forbidden = {"nohup", "tmux", "screen", "&", "disown"}
    assert forbidden.isdisjoint(bridge)
    assert forbidden.isdisjoint(final)


def test_final_two_issues_refuses_partial_evaluation_directory(tmp_path: Path) -> None:
    target = tmp_path / "partial"
    target.mkdir()
    (target / "episode_metrics.csv").write_text("episode_seed\n1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="refusing incomplete evaluation directory"):
        complete_or_absent(target, [1, 2])
