"""NumPy heterogeneous graph data model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass
class HeterogeneousGraphData:
    """Framework-independent nodes, typed edges, masks, and diagnostics."""

    defender_node_features: NDArray[np.float32]
    attacker_node_features: NDArray[np.float32]
    asset_node_features: NDArray[np.float32]
    defender_mask: NDArray[np.bool_]
    attacker_mask: NDArray[np.bool_]
    dd_edge_index: NDArray[np.int64]
    dd_edge_features: NDArray[np.float32]
    da_edge_index: NDArray[np.int64]
    da_edge_features: NDArray[np.float32]
    attacker_asset_edge_index: NDArray[np.int64]
    attacker_asset_edge_features: NDArray[np.float32]
    metadata: dict[str, Any]
