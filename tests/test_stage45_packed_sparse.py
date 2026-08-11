"""Packed sparse relation execution tests."""

from __future__ import annotations

import torch

from uav_swarm_defense.graph_learning.packed_batching import (
    pack_encoded_ego_relations,
)
from uav_swarm_defense.graph_learning.packed_message_passing import (
    packed_relation_update,
)
from uav_swarm_defense.networks.graph_blocks import RelationUpdateBlock


def _fixture() -> tuple[RelationUpdateBlock, tuple[torch.Tensor, ...]]:
    torch.manual_seed(7)
    batch, defenders, attackers, embedding = 3, 4, 6, 8
    block = RelationUpdateBlock(embedding, 3, 4, 5, "tanh", True)
    values = (
        torch.randn(batch, embedding),
        torch.randn(batch, defenders, embedding),
        torch.tensor(
            [
                [True, False, True, False],
                [False, False, False, False],
                [True, True, True, False],
            ]
        ),
        torch.randn(batch, attackers, embedding),
        torch.tensor(
            [
                [True, True, False, False, False, False],
                [False, False, False, False, False, False],
                [True, False, True, True, False, False],
            ]
        ),
        torch.randn(batch, embedding),
        torch.randn(batch, defenders, 3),
        torch.randn(batch, attackers, 4),
    )
    return block, values


def test_packed_matches_padded_relation_update() -> None:
    block, values = _fixture()
    ego, defenders, defender_mask, attackers, attacker_mask, asset, dd_edges, da_edges = values
    expected = block(
        ego,
        defenders,
        defender_mask,
        attackers,
        attacker_mask,
        asset,
        dd_edges,
        da_edges,
    )
    packed = pack_encoded_ego_relations(
        ego,
        defenders,
        defender_mask,
        attackers,
        attacker_mask,
        asset,
        dd_edges,
        da_edges,
    )
    actual = packed_relation_update(block, packed)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_packed_empty_edge_graph_is_finite() -> None:
    block, values = _fixture()
    ego, defenders, _, attackers, _, asset, dd_edges, da_edges = values
    defender_mask = torch.zeros(defenders.shape[:2], dtype=torch.bool)
    attacker_mask = torch.zeros(attackers.shape[:2], dtype=torch.bool)
    packed = pack_encoded_ego_relations(
        ego,
        defenders,
        defender_mask,
        attackers,
        attacker_mask,
        asset,
        dd_edges,
        da_edges,
        include_asset_edges=False,
    )
    assert packed.edge_src.numel() == 0
    result = packed_relation_update(block, packed)
    assert result.shape == ego.shape
    assert torch.isfinite(result).all()


def test_packed_topk_edge_bound() -> None:
    _block, values = _fixture()
    ego, defenders, defender_mask, attackers, attacker_mask, asset, dd_edges, da_edges = values
    defender_topk = torch.zeros_like(defender_mask)
    attacker_topk = torch.zeros_like(attacker_mask)
    defender_topk[:, :2] = defender_mask[:, :2]
    attacker_topk[:, :2] = attacker_mask[:, :2]
    packed = pack_encoded_ego_relations(
        ego,
        defenders,
        defender_topk,
        attackers,
        attacker_topk,
        asset,
        dd_edges,
        da_edges,
    )
    non_asset_edges = int((packed.edge_type != 2).sum())
    assert non_asset_edges <= ego.shape[0] * 4
