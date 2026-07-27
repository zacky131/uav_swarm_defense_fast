"""Action and entity mask helpers."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def target_action_mask(active_attackers: NDArray[np.bool_]) -> NDArray[np.int8]:
    """Mark active stable slots and always permit the terminal no-target action."""
    return np.concatenate((active_attackers.astype(np.int8), np.ones(1, np.int8)))
