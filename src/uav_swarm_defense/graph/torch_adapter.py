"""Lazy optional conversion of NumPy graph data to PyTorch tensors."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import numpy as np

from uav_swarm_defense.graph.data import HeterogeneousGraphData


def to_torch(graph: HeterogeneousGraphData, device: str = "cpu") -> dict[str, Any]:
    """Convert array fields lazily without requiring PyTorch for the environment."""
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "PyTorch is optional; install the 'torch' extra to use this adapter"
        ) from error
    result: dict[str, Any] = {}
    for field in fields(graph):
        value = getattr(graph, field.name)
        result[field.name] = (
            torch.as_tensor(value, device=device) if isinstance(value, np.ndarray) else value
        )
    return result
