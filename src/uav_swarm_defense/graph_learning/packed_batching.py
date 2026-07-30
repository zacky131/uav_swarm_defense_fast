"""Build packed encoded ego-relation batches with indexed edges."""

from __future__ import annotations

import torch
from torch import Tensor

from uav_swarm_defense.graph_learning.packed_schema import PackedRelationBatch

DD_EDGE = 0
DA_EDGE = 1
ASSET_EDGE = 2


def pack_encoded_ego_relations(
    ego: Tensor,
    defenders: Tensor,
    defender_mask: Tensor,
    attackers: Tensor,
    attacker_mask: Tensor,
    asset: Tensor,
    dd_edge_features: Tensor,
    da_edge_features: Tensor,
    *,
    include_asset_edges: bool = True,
) -> PackedRelationBatch:
    """Pack only retained nodes and source-to-ego edges."""
    if ego.ndim != 2 or defenders.ndim != 3 or attackers.ndim != 3:
        raise ValueError("encoded relations require [B,F], [B,D,F], and [B,A,F]")
    batch, embedding = ego.shape
    if defenders.shape[0] != batch or attackers.shape[0] != batch:
        raise ValueError("encoded entity batches must agree")
    if defenders.shape[-1] != embedding or attackers.shape[-1] != embedding:
        raise ValueError("encoded entity dimensions must agree")
    if asset.shape != ego.shape:
        raise ValueError("asset encoding must match ego encoding")
    if dd_edge_features.shape[:2] != defenders.shape[:2]:
        raise ValueError("defender edge features must match defender slots")
    if da_edge_features.shape[:2] != attackers.shape[:2]:
        raise ValueError("attacker edge features must match attacker slots")
    edge_width = max(dd_edge_features.shape[-1], da_edge_features.shape[-1])
    nodes: list[Tensor] = []
    node_batches: list[Tensor] = []
    edge_sources: list[int] = []
    edge_destinations: list[int] = []
    edge_types: list[int] = []
    edge_values: list[Tensor] = []
    graph_ptr = [0]
    ego_indexes: list[int] = []
    zero_edge = torch.zeros(
        edge_width,
        dtype=ego.dtype,
        device=ego.device,
    )

    def padded_edge(value: Tensor) -> Tensor:
        if value.shape[-1] == edge_width:
            return value
        return torch.nn.functional.pad(value, (0, edge_width - value.shape[-1]))

    for graph in range(batch):
        ego_index = len(nodes)
        ego_indexes.append(ego_index)
        nodes.append(ego[graph])
        node_batches.append(torch.tensor(graph, device=ego.device))
        for slot in torch.nonzero(defender_mask[graph].bool()).flatten().tolist():
            source = len(nodes)
            nodes.append(defenders[graph, slot])
            node_batches.append(torch.tensor(graph, device=ego.device))
            edge_sources.append(source)
            edge_destinations.append(ego_index)
            edge_types.append(DD_EDGE)
            edge_values.append(padded_edge(dd_edge_features[graph, slot]))
        for slot in torch.nonzero(attacker_mask[graph].bool()).flatten().tolist():
            source = len(nodes)
            nodes.append(attackers[graph, slot])
            node_batches.append(torch.tensor(graph, device=ego.device))
            edge_sources.append(source)
            edge_destinations.append(ego_index)
            edge_types.append(DA_EDGE)
            edge_values.append(padded_edge(da_edge_features[graph, slot]))
        nodes.append(asset[graph])
        node_batches.append(torch.tensor(graph, device=ego.device))
        if include_asset_edges:
            edge_sources.append(len(nodes) - 1)
            edge_destinations.append(ego_index)
            edge_types.append(ASSET_EDGE)
            edge_values.append(zero_edge)
        graph_ptr.append(len(nodes))
    empty_long = torch.empty(0, dtype=torch.long, device=ego.device)
    return PackedRelationBatch(
        torch.stack(nodes),
        torch.stack(node_batches).long(),
        torch.tensor(edge_sources, dtype=torch.long, device=ego.device)
        if edge_sources
        else empty_long,
        torch.tensor(edge_destinations, dtype=torch.long, device=ego.device)
        if edge_destinations
        else empty_long,
        torch.tensor(edge_types, dtype=torch.long, device=ego.device) if edge_types else empty_long,
        torch.stack(edge_values)
        if edge_values
        else torch.empty(0, edge_width, dtype=ego.dtype, device=ego.device),
        torch.tensor(graph_ptr, dtype=torch.long, device=ego.device),
        torch.tensor(ego_indexes, dtype=torch.long, device=ego.device),
    )


def packed_tensor_bytes(batch: PackedRelationBatch) -> int:
    """Return exact storage bytes for packed tensor fields."""
    return sum(
        tensor.numel() * tensor.element_size()
        for tensor in (
            batch.node_features,
            batch.node_batch_index,
            batch.edge_src,
            batch.edge_dst,
            batch.edge_type,
            batch.edge_features,
            batch.graph_ptr,
            batch.ego_node_index,
        )
    )
