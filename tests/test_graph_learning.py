"""Local structured, set, relation, attention, and reachability invariants."""

from __future__ import annotations

from dataclasses import replace

import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.inference_benchmark import (
    benchmark_actor_batches,
    benchmark_critic_batches,
)
from uav_swarm_defense.graph_learning.local_edges import (
    build_local_actor_graph,
    masked_mean,
    observed_reachability_edge_features,
)
from uav_swarm_defense.graph_learning.local_entities import (
    structured_actor_batch_from_flat,
)
from uav_swarm_defense.graph_learning.pruning import deterministic_topk_mask
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.trainer import build_algorithm
from uav_swarm_defense.networks.deepsets_actor import DeepSetsActorEncoder
from uav_swarm_defense.networks.relation_actor import RelationActorEncoder


def _local_flat(seed: int = 4) -> tuple[torch.Tensor, object]:
    config = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=seed)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    env.close()
    return flat, config


def _deepsets() -> DeepSetsActorEncoder:
    torch.manual_seed(3)
    return DeepSetsActorEncoder(4, 20, 16)


def test_structured_actor_batch_shapes() -> None:
    flat, _ = _local_flat()
    batch = structured_actor_batch_from_flat(flat, 4, 20)
    assert batch.ego_features.shape == (4, 14)
    assert batch.defender_features.shape == (4, 4, 12)
    assert batch.defender_mask.shape == (4, 4)
    assert batch.attacker_features.shape == (4, 20, 14)
    assert batch.attacker_mask.shape == (4, 20)
    assert batch.asset_features.shape == (4, 6)


def test_masked_deepsets_is_permutation_invariant() -> None:
    flat, _ = _local_flat()
    batch = structured_actor_batch_from_flat(flat, 4, 20)
    order = torch.tensor([3, 1, 0, 2])
    attacker_order = torch.arange(19, -1, -1)
    permuted = torch.cat(
        (
            batch.ego_features,
            batch.defender_features[:, order].reshape(4, -1),
            batch.defender_mask[:, order],
            batch.attacker_features[:, attacker_order].reshape(4, -1),
            batch.attacker_mask[:, attacker_order],
            batch.asset_features,
        ),
        dim=-1,
    )
    encoder = _deepsets().eval()
    assert torch.allclose(encoder(flat), encoder(permuted), atol=1e-6)


def test_masked_hidden_entities_do_not_affect_actor_output() -> None:
    flat, _ = _local_flat()
    batch = structured_actor_batch_from_flat(flat, 4, 20)
    hidden_attackers = ~batch.attacker_mask
    hidden_defenders = ~batch.defender_mask
    changed = flat.clone()
    attacker_start = 14 + 4 * 12 + 4
    attacker_values = changed[:, attacker_start : attacker_start + 20 * 14].reshape(4, 20, 14)
    defender_values = changed[:, 14 : 14 + 4 * 12].reshape(4, 4, 12)
    attacker_values[hidden_attackers] = 99.0
    defender_values[hidden_defenders] = -99.0
    encoder = _deepsets().eval()
    assert torch.equal(encoder(flat), encoder(changed))


def test_packet_dropped_teammate_invisibility() -> None:
    flat, _ = _local_flat()
    batch = structured_actor_batch_from_flat(flat, 4, 20)
    changed = flat.clone()
    defender_values = changed[:, 14 : 14 + 4 * 12].reshape(4, 4, 12)
    defender_values[~batch.defender_mask] = 123.0
    encoder = _deepsets().eval()
    assert torch.equal(encoder(flat), encoder(changed))


def test_empty_neighborhoods_and_all_masked_mean_are_finite() -> None:
    flat, config = _local_flat()
    batch = structured_actor_batch_from_flat(flat, 4, 20)
    defender_mask_start = 14 + 4 * 12
    attacker_mask_start = defender_mask_start + 4 + 20 * 14
    empty = flat.clone()
    empty[:, defender_mask_start : defender_mask_start + 4] = 0
    empty[:, attacker_mask_start : attacker_mask_start + 20] = 0
    encoder = RelationActorEncoder(
        4,
        20,
        GraphFeatureSpec.from_environment(config),
        "relation_full",
        None,
        16,
        2,
    )
    assert torch.isfinite(encoder(empty)).all()
    assert torch.equal(
        masked_mean(torch.randn(2, 3, 5), torch.zeros(2, 3, dtype=torch.bool)),
        torch.zeros(2, 5),
    )
    assert batch.defender_mask.shape == (4, 4)


def test_reachability_uses_observed_tracks_and_is_finite() -> None:
    flat, config = _local_flat()
    batch = structured_actor_batch_from_flat(flat, 4, 20)
    spec = GraphFeatureSpec.from_environment(config)
    baseline = observed_reachability_edge_features(batch, spec)
    noisy_flat = flat.clone()
    attacker_start = 14 + 4 * 12 + 4
    noisy_attackers = noisy_flat[:, attacker_start : attacker_start + 20 * 14].reshape(4, 20, 14)
    visible = batch.attacker_mask
    noisy_attackers[..., 0][visible] += 0.1
    noisy = observed_reachability_edge_features(
        structured_actor_batch_from_flat(noisy_flat, 4, 20), spec
    )
    assert torch.isfinite(baseline).all()
    if visible.any():
        assert not torch.equal(baseline[visible], noisy[visible])
    larger_capture = observed_reachability_edge_features(
        batch, replace(spec, capture_radius=spec.capture_radius * 2)
    )
    assert torch.all(larger_capture[..., 8] <= baseline[..., 8] + 1e-7)


def test_hidden_or_missed_attacker_produces_no_edge() -> None:
    flat, config = _local_flat()
    batch = structured_actor_batch_from_flat(flat, 4, 20)
    graph = build_local_actor_graph(
        batch,
        GraphFeatureSpec.from_environment(config),
        "relation_reachability",
    )
    assert not graph.da_edge_mask[~batch.attacker_mask].any()
    assert torch.equal(
        graph.da_edge_features[~batch.attacker_mask],
        torch.zeros_like(graph.da_edge_features[~batch.attacker_mask]),
    )
    assert graph.da_edge_features.shape[-1] == 12


def test_distance_pruning_bounds_teammate_and_attacker_degree() -> None:
    flat, config = _local_flat()
    batch = structured_actor_batch_from_flat(flat, 4, 20)
    graph = build_local_actor_graph(
        batch,
        GraphFeatureSpec.from_environment(config),
        "relation_distance",
        top_k=2,
    )
    assert torch.all(graph.dd_edge_mask.sum(-1) <= 2)
    assert torch.all(graph.da_edge_mask.sum(-1) <= 2)


def test_deterministic_topk_ties_and_degree_bound() -> None:
    scores = torch.ones(2, 5)
    valid = torch.ones(2, 5, dtype=torch.bool)
    first = deterministic_topk_mask(scores, valid, 2)
    second = deterministic_topk_mask(scores, valid, 2)
    assert torch.equal(first, second)
    assert first.sum(dim=-1).tolist() == [2, 2]
    assert first[0].tolist() == [True, True, False, False, False]


def test_all_graph_actor_variants_have_bounded_finite_actions() -> None:
    flat, config = _local_flat()
    state_dim = 4 * 10 + 20 * 10 + 8
    for actor_encoder in (
        "deepsets",
        "relation_full",
        "relation_distance",
        "attention",
        "relation_reachability",
        "relation_reachability_topk",
    ):
        learning = TrainingConfig(
            algorithm="mappo",
            actor_encoder=actor_encoder,
            critic_encoder="m2_team_value",
            critic_variant="team_value",
            hidden_sizes=[16],
            actor_head_hidden_sizes=[16],
            graph_embedding_dim=16,
            graph_attention_heads=4,
            num_envs=1,
            rollout_steps=1,
            num_minibatches=1,
            update_epochs=1,
        )
        algorithm = build_algorithm(
            learning,
            flat.shape[-1],
            state_dim,
            14,
            torch.device("cpu"),
            4,
            20,
            config,
        )
        actions = algorithm.actor.deterministic(flat)
        assert actions.shape == (4, 2)
        assert torch.isfinite(actions).all()
        assert torch.all(actions.abs() <= 1)


def test_batch_one_latency_benchmark_smoke() -> None:
    flat, config = _local_flat()
    learning = TrainingConfig(
        algorithm="mappo",
        actor_encoder="deepsets",
        critic_encoder="m2_team_value",
        critic_variant="team_value",
        hidden_sizes=[16],
        actor_head_hidden_sizes=[16],
        graph_embedding_dim=16,
        graph_attention_heads=4,
        num_envs=1,
        rollout_steps=1,
        num_minibatches=1,
        update_epochs=1,
    )
    algorithm = build_algorithm(
        learning,
        flat.shape[-1],
        248,
        14,
        torch.device("cpu"),
        4,
        20,
        config,
    )
    result = benchmark_actor_batches(
        algorithm.actor,
        flat,
        torch.device("cpu"),
        batch_sizes=(1,),
        iterations=2,
    )["1"]
    assert result["p50_total_batch_latency_seconds"] > 0
    assert result["decisions_per_second"] > 0
    critic = benchmark_critic_batches(
        algorithm,
        flat,
        torch.zeros(248),
        14,
        torch.device("cpu"),
        batch_sizes=(1,),
        iterations=2,
    )["1"]
    assert critic["p50_total_batch_latency_seconds"] > 0
    assert critic["values_per_second"] > 0
