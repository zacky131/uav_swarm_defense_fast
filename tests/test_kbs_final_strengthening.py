"""Regression tests for the final KBS strengthening workflow."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.kbs.train_topk import command, run_name
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.networks.actor_factory import build_actor
from uav_swarm_defense.networks.encoded_actor import EncodedActor
from uav_swarm_defense.networks.relation_actor import RelationActorEncoder

ROOT = Path(__file__).resolve().parents[1]


def test_confirmatory_manifest_is_frozen_and_disjoint() -> None:
    path = ROOT / "configs/evaluation/kbs_confirmatory_test_seeds.json"
    seeds = json.loads(path.read_text(encoding="utf-8"))
    assert seeds == list(range(910_000, 910_400))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "2ea15cc85f9c4387e4f0c1bbcec79eab406d21abafa5ea8da58e9cb9a19729f0"
    )


def test_topk_configs_change_only_focused_relation_budget() -> None:
    k1 = load_training_config(ROOT / "configs/kbs/topk_k1.yaml")
    k4 = load_training_config(ROOT / "configs/kbs/topk_k4.yaml")
    full = load_training_config(ROOT / "configs/kbs/topk_all_valid.yaml")
    assert (k1.actor_encoder, k1.graph_top_k) == ("relation_distance", 1)
    assert (k4.actor_encoder, k4.graph_top_k) == ("relation_distance", 4)
    assert full.actor_encoder == "relation_full"
    for config in (k1, k4, full):
        assert config.critic_encoder == "m2_team_value"
        assert config.total_environment_steps == 200_000
        assert config.validation_seed_file == "configs/evaluation/stage3_validation_seeds.json"


def test_topk_training_command_is_foreground_two_phase() -> None:
    bridge = command("k1", "bridge", 3)
    final = command("k1", "final", 3)
    assert run_name("k1", "bridge", 3) in bridge
    assert run_name("k1", "final", 3) in final
    assert "200000" in bridge
    assert "500000" in final
    assert "--initialize-from" in final


def test_all_valid_actor_builds_without_a_topk_mask() -> None:
    config = load_training_config(ROOT / "configs/kbs/topk_all_valid.yaml")
    environment = load_config(ROOT / "configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    try:
        adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
        actor = build_actor(adapter.flat_dim, 2, config, environment)
        assert isinstance(actor, EncodedActor)
        assert isinstance(actor.encoder, RelationActorEncoder)
        assert actor.encoder.top_k is None
    finally:
        env.close()


def test_strict_local_observation_zeros_global_actor_fields() -> None:
    config = load_config(ROOT / "configs/kbs/strict_local_final.yaml")
    assert config.observation.strict_local_actor
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=17)
    try:
        for observation in observations.values():
            np.testing.assert_array_equal(observation["ego"][12:14], np.zeros(2))
            np.testing.assert_array_equal(observation["defenders"][:, 9:11], np.zeros((4, 2)))
            np.testing.assert_array_equal(observation["attackers"][:, 12], np.zeros(20))
            np.testing.assert_array_equal(observation["base_summary"][1:4], np.zeros(3))
    finally:
        env.close()
