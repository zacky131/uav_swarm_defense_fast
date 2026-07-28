"""Torch availability and device selection."""

from __future__ import annotations


def require_torch():
    """Import externally managed PyTorch or fail with installation guidance."""
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "Stage 2 learning requires an externally managed PyTorch installation; "
            "install the build appropriate for this machine before using learning modules"
        ) from error
    return torch


def select_device(requested: str):
    """Resolve ``auto`` to CUDA when available, otherwise CPU."""
    torch = require_torch()
    name = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if requested == "auto" and not torch.cuda.is_available():
        name = "cpu"
    return torch.device(name)
