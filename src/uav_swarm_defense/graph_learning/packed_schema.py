"""Packed sparse relation representation without dense adjacency tensors."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class PackedRelationBatch:
    """One concatenated batch of variable-size local relation graphs."""

    node_features: Tensor
    node_batch_index: Tensor
    edge_src: Tensor
    edge_dst: Tensor
    edge_type: Tensor
    edge_features: Tensor
    graph_ptr: Tensor
    ego_node_index: Tensor
