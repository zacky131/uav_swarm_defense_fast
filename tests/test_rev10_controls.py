"""Information-boundary, budget, parameter, and checkpoint tests for Rev10."""

from dataclasses import replace

import pytest
import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.graph_learning.local_edges import build_local_actor_graph
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec, StructuredActorBatch
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.networks.actor_factory import build_actor


def inputs():
    env = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    torch.manual_seed(317)
    dd, ad = torch.rand(2, 4, 12), torch.rand(2, 20, 14)
    dd[:, :, 4] = torch.tensor([0.1, 0.3, 0.6, 0.9])
    ad[:, :, 4] = torch.linspace(0.1, 0.95, 20)
    batch = StructuredActorBatch(
        torch.rand(2, 14),
        dd,
        torch.ones(2, 4, dtype=torch.bool),
        ad,
        torch.ones(2, 20, dtype=torch.bool),
        torch.rand(2, 6),
    )
    return env, batch


def flatten(batch):
    return torch.cat(
        (
            batch.ego_features,
            batch.defender_features.flatten(1),
            batch.defender_mask.float(),
            batch.attacker_features.flatten(1),
            batch.attacker_mask.float(),
            batch.asset_features,
        ),
        -1,
    )


def actor(env, method):
    path = (
        "configs/kbs/topk_k1.yaml" if method == "canonical" else f"configs/kbs/rev10_{method}.yaml"
    )
    config = load_training_config(path)
    return build_actor(372, 2, config, env)


def test_filtered_input_matches_canonical_selected_records():
    env, batch = inputs()
    graph = build_local_actor_graph(
        batch, GraphFeatureSpec.from_environment(env), "relation_distance", 1
    )
    filtered = actor(env, "filtered_mlp_k1").encoder.selected_input(flatten(batch))
    assert filtered.shape == (2, 64)
    expected = torch.cat(
        (
            batch.ego_features,
            batch.asset_features,
            batch.defender_features[:, 0],
            batch.attacker_features[:, 0],
            graph.dd_edge_features[:, 0],
            graph.da_edge_features[:, 0],
            torch.ones(2, 2),
        ),
        -1,
    )
    torch.testing.assert_close(filtered, expected, rtol=0, atol=0)


@pytest.mark.parametrize("method", ["canonical", "filtered_mlp_k1"])
def test_unselected_records_cannot_change_actions(method):
    env, batch = inputs()
    policy = actor(env, method)
    before = policy.deterministic(flatten(batch))
    dd, ad = batch.defender_features.clone(), batch.attacker_features.clone()
    dd[:, 1:, :] = 0.99
    ad[:, 1:, :] = 0.99
    after = policy.deterministic(
        flatten(replace(batch, defender_features=dd, attacker_features=ad))
    )
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_filtered_permutation_and_empty_neighborhoods():
    env, batch = inputs()
    policy = actor(env, "filtered_mlp_k1")
    shuffled = replace(
        batch,
        defender_features=batch.defender_features.flip(1),
        defender_mask=batch.defender_mask.flip(1),
        attacker_features=batch.attacker_features.flip(1),
        attacker_mask=batch.attacker_mask.flip(1),
    )
    torch.testing.assert_close(
        policy.deterministic(flatten(batch)), policy.deterministic(flatten(shuffled))
    )
    empty = replace(
        batch,
        defender_mask=torch.zeros_like(batch.defender_mask),
        attacker_mask=torch.zeros_like(batch.attacker_mask),
    )
    selected = policy.encoder.selected_input(flatten(empty))
    assert not selected[:, 20:].any()
    action = policy.deterministic(flatten(empty))
    assert torch.isfinite(action).all()
    action.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters())


def test_matched_prior_changes_ranking_only():
    env, batch = inputs()
    # Force a farther attacker to dominate the historical analytical score.
    ad = batch.attacker_features.clone()
    ad[:, :, 8] = -1
    ad[:, 1, 8] = 1
    batch = replace(batch, attacker_features=ad)
    spec = GraphFeatureSpec.from_environment(env)
    nearest = build_local_actor_graph(batch, spec, "relation_distance", 1)
    analytical = build_local_actor_graph(batch, spec, "relation_reachability_topk", 1)
    matched = build_local_actor_graph(batch, spec, "relation_prior_matched", 1)
    assert torch.equal(matched.dd_edge_mask, nearest.dd_edge_mask)
    assert torch.equal(matched.da_edge_mask, analytical.da_edge_mask)
    assert not torch.equal(matched.da_edge_mask, nearest.da_edge_mask)
    assert (matched.dd_edge_mask.sum(-1) == 1).all()
    assert (matched.da_edge_mask.sum(-1) == 1).all()
    assert matched.da_edge_features.shape[-1] == nearest.da_edge_features.shape[-1] == 8
    canonical, alternative = actor(env, "canonical"), actor(env, "reachability_matched_k1")
    assert {k: v.shape for k, v in canonical.state_dict().items()} == {
        k: v.shape for k, v in alternative.state_dict().items()
    }
    assert sum(p.numel() for p in canonical.parameters()) == sum(
        p.numel() for p in alternative.parameters()
    )
    for field in ("defender_features", "attacker_features", "ego_features", "asset_features"):
        assert torch.equal(getattr(nearest, field), getattr(matched, field))


@pytest.mark.parametrize("method", ["filtered_mlp_k1", "reachability_matched_k1"])
def test_configs_change_only_postselection_architecture_or_prior(method):
    canonical = load_training_config("configs/kbs/topk_k1.yaml").model_dump()
    config = load_training_config(f"configs/kbs/rev10_{method}.yaml").model_dump()
    assert {k for k in config if config[k] != canonical[k]} == {"actor_encoder"}
