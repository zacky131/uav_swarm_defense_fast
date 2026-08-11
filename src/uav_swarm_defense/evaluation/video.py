"""Optional rollout video writer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def write_video(frames: list[NDArray[np.uint8]], path: str | Path, fps: int = 5) -> None:
    """Write RGB frames using the optional ImageIO dependency."""
    if not frames:
        raise ValueError("at least one RGB frame is required")
    try:
        import imageio.v3 as imageio
    except ImportError as error:
        raise RuntimeError("Install the 'video' extra to write rollout videos") from error
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stacked = np.stack(frames)
    if target.suffix.lower() == ".gif":
        imageio.imwrite(target, stacked, duration=1000.0 / fps, loop=0)
    else:
        imageio.imwrite(target, stacked, fps=fps)
