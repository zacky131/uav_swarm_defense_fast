"""CASEC-inspired action-proxy and learned sparsification invariants."""

from __future__ import annotations

import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph_learning.local_entities import structured_actor_batch_from_flat
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.networks.actor_factory import build_actor
from uav_swarm_defense.networks.casec_sparse_relation_actor import (
    CASECSparseRelationActorEncoder,
)
from uav_swarm_defense.networks.pairwise_action_proxy import (
    PairwiseActionProxy,
    topk_importance_mask,
)


def _fixture() -> tuple[torch.Tensor, object]:
    config = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=6240)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    env.close()
    return flat, config


def _encoder(config: object) -> CASECSparseRelationActorEncoder:
    torch.manual_seed(9)
    return CASECSparseRelationActorEncoder(
        4, 20, GraphFeatureSpec.from_environment(config), 2, 2, 40, 2, "tanh", True, 32
    )


def _permuted(flat: torch.Tensor) -> torch.Tensor:
    batch = structured_actor_batch_from_flat(flat, 4, 20)
    defenders = torch.tensor([3, 1, 0, 2])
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


def test_casec_importance_is_action_probe_variance() -> None:
    proxy = PairwiseActionProxy(8, 3, "tanh", True)
    pairs = torch.randn(2, 5, 8)
    probes = proxy.action_probes.view(1, 1, -1, 3)
    expanded = pairs[:, :, None, :].expand(-1, -1, len(proxy.action_probes), -1)
    expected = proxy(expanded, probes).var(-1, unbiased=False)
    assert torch.allclose(proxy.importance(pairs), expected)


def test_casec_topk_masks_exact_valid_counts() -> None:
    scores = torch.tensor([[4.0, 3.0, 2.0, 1.0], [4.0, 3.0, 2.0, 1.0]])
    mask = torch.tensor([[True, False, True, True], [False, True, False, False]])
    selected = topk_importance_mask(scores, mask, 2)
    assert selected.sum(-1).tolist() == [2, 1]
    assert not selected[~mask].any()


def test_casec_permutation_shape_auxiliary_gradient_and_padding() -> None:
    flat, config = _fixture()
    encoder = _encoder(config)
    output = encoder(flat)
    assert output.shape == (4, 40)
    assert torch.allclose(output, encoder(_permuted(flat)), atol=2e-5)
    learning = load_training_config("configs/baselines/casec_inspired_sparse_ppo.yaml")
    actor = build_actor(flat.shape[-1], 2, learning, config)
    policy_actions = actor.deterministic(flat)
    assert policy_actions.shape == (4, 2)
    assert torch.isfinite(policy_actions).all() and torch.all(policy_actions.abs() <= 1)
    actions = torch.zeros(len(flat), 2)
    loss = encoder.auxiliary_loss(flat, actions, torch.randn(len(flat)))
    loss.backward()
    proxy_gradients = [parameter.grad for parameter in encoder.pairwise_proxy.parameters()]
    assert all(
        gradient is not None and torch.isfinite(gradient).all() for gradient in proxy_gradients
    )
    defender_mask = 14 + 4 * 12
    attacker_mask = defender_mask + 4 + 20 * 14
    empty = flat.clone()
    empty[:, defender_mask : defender_mask + 4] = 0
    empty[:, attacker_mask : attacker_mask + 20] = 0
    assert torch.isfinite(encoder(empty)).all()
    assert encoder.last_selected_mask is not None
    assert encoder.last_selected_mask[:, :-1].sum() == 0
