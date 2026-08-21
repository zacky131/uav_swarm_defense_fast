"""Guards for the bounded Reachability-k1 and final-validation stage."""

from __future__ import annotations

import torch

from scripts.kbs.final_completion_common import (
    REACHABILITY_K1_CONFIG,
    REACHABILITY_K2_CONFIG,
    ROOT,
)
from scripts.kbs.freeze_reachability_k1 import assert_only_budget_changed
from scripts.kbs.train_reachability_k1 import command
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph_learning.local_edges import (
    build_local_actor_graph,
    observed_reachability_edge_features,
)
from uav_swarm_defense.graph_learning.local_entities import structured_actor_batch_from_flat
from uav_swarm_defense.graph_learning.pruning import deterministic_topk_mask
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.networks.actor_factory import build_actor


def _structured():
    config = load_config(ROOT / "configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=127)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    return (
        env,
        flat,
        structured_actor_batch_from_flat(flat, 4, 20),
        GraphFeatureSpec.from_environment(config),
    )


def test_reachability_k1_only_changes_relation_budget() -> None:
    result = assert_only_budget_changed()
    assert result["actor_parameter_counts"] == {"reachability_k1": 70420, "reachability_k2": 70420}
    assert result["critic_encoder"] == "m2_team_value"


def test_reachability_k1_retains_one_attacker_and_preserves_teammates() -> None:
    env, _, structured, spec = _structured()
    try:
        graph = build_local_actor_graph(structured, spec, "relation_reachability_topk", 1)
        assert torch.equal(graph.dd_edge_mask, structured.defender_mask.bool())
        assert torch.all(graph.da_edge_mask.sum(dim=-1) <= 1)
        empty = structured.__class__(
            structured.ego_features,
            structured.defender_features,
            torch.zeros_like(structured.defender_mask),
            structured.attacker_features,
            torch.zeros_like(structured.attacker_mask),
            structured.asset_features,
        )
        zero = build_local_actor_graph(empty, spec, "relation_reachability_topk", 1)
        assert not zero.dd_edge_mask.any() and not zero.da_edge_mask.any()
        assert (
            torch.isfinite(zero.dd_edge_features).all()
            and torch.isfinite(zero.da_edge_features).all()
        )
    finally:
        env.close()


def test_reachability_score_is_unchanged_and_k1_is_subset_of_k2() -> None:
    env, _, structured, spec = _structured()
    try:
        edges = observed_reachability_edge_features(structured, spec)
        score = (
            edges[..., 9]
            + structured.attacker_features[..., 8]
            - structured.attacker_features[..., 4]
        )
        expected_k1 = deterministic_topk_mask(score, structured.attacker_mask.bool(), 1)
        graph_k1 = build_local_actor_graph(structured, spec, "relation_reachability_topk", 1)
        graph_k2 = build_local_actor_graph(structured, spec, "relation_reachability_topk", 2)
        assert torch.equal(graph_k1.da_edge_mask, expected_k1)
        assert torch.all(~graph_k1.da_edge_mask | graph_k2.da_edge_mask)
    finally:
        env.close()


def test_equal_scores_have_deterministic_stable_slot_tie_break() -> None:
    scores = torch.ones(2, 4)
    valid = torch.ones(2, 4, dtype=torch.bool)
    first = deterministic_topk_mask(scores, valid, 1)
    second = deterministic_topk_mask(scores, valid, 1)
    assert torch.equal(first, second)
    assert torch.equal(first.nonzero()[:, 1], torch.zeros(2, dtype=torch.long))


def test_actor_dimensions_parameters_and_outputs_are_unchanged() -> None:
    config = load_config(ROOT / "configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(config)
    try:
        observations, _ = env.reset(seed=99)
        adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
        flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
        actors = [
            build_actor(adapter.flat_dim, 2, load_training_config(ROOT / path), config)
            for path in (REACHABILITY_K1_CONFIG, REACHABILITY_K2_CONFIG)
        ]
        assert [sum(p.numel() for p in actor.parameters()) for actor in actors] == [70420, 70420]
        for actor in actors:
            action = actor.deterministic(flat)
            assert action.shape == (4, 2)
            assert torch.isfinite(action).all()
    finally:
        env.close()


def test_training_commands_are_sequential_foreground_two_phase() -> None:
    bridge = command("bridge", 2)
    final = command("final", 2)
    assert "200000" in bridge and "500000" in final
    assert "--initialize-from" in final and "--transfer-mode" in final
    forbidden = {"nohup", "tmux", "screen", "disown", "&"}
    assert forbidden.isdisjoint(bridge) and forbidden.isdisjoint(final)
