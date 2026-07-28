"""Array-to-PettingZoo action conversion."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def action_array_to_dict(
    actions: NDArray[np.floating], agents: list[str]
) -> dict[str, NDArray[np.float32]]:
    """Convert ``[N, action_dim]`` into a motion-action dictionary."""
    array = np.asarray(actions, dtype=np.float32)
    if array.shape != (len(agents), 2):
        raise ValueError(f"actions have shape {array.shape}, expected {(len(agents), 2)}")
    if not np.isfinite(array).all() or np.any(np.abs(array) > 1.0 + 1e-6):
        raise ValueError("vector actions must be finite and inside [-1, 1]")
    return {agent: array[index] for index, agent in enumerate(agents)}
