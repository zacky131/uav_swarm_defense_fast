"""MAGAT-inspired masked relation-attention invariants."""

from __future__ import annotations

import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph_learning.local_entities import structured_actor_batch_from_flat
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.networks.actor_factory import build_actor
from uav_swarm_defense.networks.magat_relation_actor import MAGATRelationActorEncoder


def _fixture() -> tuple[torch.Tensor, object]:
    config = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=6200)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    env.close()
    return flat, config


def _encoder(config: object) -> MAGATRelationActorEncoder:
    torch.manual_seed(12)
    return MAGATRelationActorEncoder(
        4, 20, GraphFeatureSpec.from_environment(config), 40, 2, 4, "tanh", True, 32
    )


def _permuted(flat: torch.Tensor) -> torch.Tensor:
    batch = structured_actor_batch_from_flat(flat, 4, 20)
    defenders = torch.tensor([2, 0, 3, 1])
    attackers = torch.arange(19, -1, -1)
    return torch.cat(
        (
            batch.ego_features,
            batch.defender_features[:, defenders].reshape(len(flat), -1),
            batch.defender_mask[:, defenders],
            batch.attacker_features[:, attackers].reshape(len(flat), -1),
            batch.attacker_mask[:, attackers],
            batch.asset_features,
        ),
        -1,
    )


def test_magat_masks_normalization_permutation_and_shape() -> None:
    flat, config = _fixture()
    encoder = _encoder(config).eval()
    output = encoder(flat)
    assert output.shape == (4, 40)
    weights = encoder.last_attention_weights
    mask = encoder.last_attention_mask
    assert weights is not None and mask is not None
    assert torch.equal(
        weights.masked_select(~mask[:, None, :]),
        torch.zeros_like(weights.masked_select(~mask[:, None, :])),
    )
    assert torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1)))
    assert torch.allclose(output, encoder(_permuted(flat)), atol=2e-5)
    learning = load_training_config("configs/baselines/magat_inspired_ppo.yaml")
    actor = build_actor(flat.shape[-1], 2, learning, config)
    actions = actor.deterministic(flat)
    assert actions.shape == (4, 2)
    assert torch.isfinite(actions).all() and torch.all(actions.abs() <= 1)


def test_magat_all_padding_finite_and_attention_gradients() -> None:
    flat, config = _fixture()
    defender_mask = 14 + 4 * 12
    attacker_mask = defender_mask + 4 + 20 * 14
    empty = flat.clone()
    empty[:, defender_mask : defender_mask + 4] = 0
    empty[:, attacker_mask : attacker_mask + 20] = 0
    encoder = _encoder(config)
    output = encoder(empty)
    assert torch.isfinite(output).all()
    encoder(flat).square().mean().backward()
    layer = encoder.layers[0]
    parameters = (
        layer.attention.query.weight,
        layer.attention.key.weight,
        layer.attention.value.weight,
        next(layer.dd_relation.parameters()),
    )
    assert all(parameter.grad is not None for parameter in parameters)
    assert all(torch.isfinite(parameter.grad).all() for parameter in parameters)
