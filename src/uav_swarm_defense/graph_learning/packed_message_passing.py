"""Indexed sparse execution equivalent to one padded relation update block."""

from __future__ import annotations

import torch
from torch import Tensor

from uav_swarm_defense.graph_learning.packed_batching import (
    ASSET_EDGE,
    DA_EDGE,
    DD_EDGE,
)
from uav_swarm_defense.graph_learning.packed_schema import PackedRelationBatch
from uav_swarm_defense.networks.graph_blocks import RelationUpdateBlock


def _mean_by_graph(
    values: Tensor,
    graph_indexes: Tensor,
    graph_count: int,
) -> Tensor:
    output = torch.zeros(
        graph_count,
        values.shape[-1],
        dtype=values.dtype,
        device=values.device,
    )
    counts = torch.zeros(
        graph_count,
        1,
        dtype=values.dtype,
        device=values.device,
    )
    if values.shape[0]:
        output.index_add_(0, graph_indexes, values)
        counts.index_add_(
            0,
            graph_indexes,
            torch.ones(values.shape[0], 1, dtype=values.dtype, device=values.device),
        )
    return output / counts.clamp_min(1.0)


def packed_relation_update(
    block: RelationUpdateBlock,
    batch: PackedRelationBatch,
) -> Tensor:
    """Apply existing learned weights using only retained packed edges."""
    graph_count = batch.ego_node_index.numel()
    ego = batch.node_features[batch.ego_node_index]
    embedding = ego.shape[-1]
    aggregated: dict[int, Tensor] = {}
    for edge_type in (DD_EDGE, DA_EDGE):
        selected = batch.edge_type == edge_type
        sources = batch.node_features[batch.edge_src[selected]]
        destinations = batch.node_features[batch.edge_dst[selected]]
        if edge_type == DD_EDGE:
            width = block.dd_edge_encoder[0].in_features
            edge_embedding = block.dd_edge_encoder(batch.edge_features[selected, :width])
            messages = block.dd_message(torch.cat((sources, destinations, edge_embedding), dim=-1))
        else:
            width = block.da_edge_encoder[0].in_features
            edge_embedding = block.da_edge_encoder(batch.edge_features[selected, :width])
            messages = block.da_message(torch.cat((sources, destinations, edge_embedding), dim=-1))
        graph_indexes = batch.node_batch_index[batch.edge_dst[selected]]
        aggregated[edge_type] = _mean_by_graph(messages, graph_indexes, graph_count)
    asset_selected = batch.edge_type == ASSET_EDGE
    asset_messages = torch.zeros(
        graph_count,
        embedding,
        dtype=ego.dtype,
        device=ego.device,
    )
    if torch.any(asset_selected):
        sources = batch.node_features[batch.edge_src[asset_selected]]
        destinations = batch.node_features[batch.edge_dst[asset_selected]]
        messages = block.asset_message(torch.cat((sources, destinations), dim=-1))
        graphs = batch.node_batch_index[batch.edge_dst[asset_selected]]
        asset_messages.index_add_(0, graphs, messages)
    combined = torch.cat(
        (
            ego,
            aggregated[DD_EDGE],
            aggregated[DA_EDGE],
            asset_messages,
        ),
        dim=-1,
    )
    return block.normalization(ego + block.update(combined))
