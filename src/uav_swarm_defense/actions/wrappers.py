"""Convenience action adapters."""

from typing import Any

import numpy as np
from numpy.typing import NDArray


def motion_from_action(action: Any) -> NDArray[np.float32]:
    """Extract a float32 motion vector from either supported profile."""
    raw = action["motion"] if isinstance(action, dict) else action
    return np.asarray(raw, dtype=np.float32)
