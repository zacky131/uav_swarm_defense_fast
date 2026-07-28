"""Centralized deterministic random seeding."""

from __future__ import annotations

import random

import numpy as np

from uav_swarm_defense.learning.device import require_torch


def seed_everything(
    seed: int, torch_deterministic: bool = False, cuda_benchmark: bool = False
) -> None:
    """Seed Python, NumPy, and Torch and configure CUDA determinism."""
    torch = require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = torch_deterministic
    torch.backends.cudnn.benchmark = cuda_benchmark
