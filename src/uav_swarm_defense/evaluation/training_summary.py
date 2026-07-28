"""Training-run summary helpers."""

from __future__ import annotations

from pathlib import Path


def write_summary(path: str | Path, algorithm: str, step: int, best_metric: float) -> None:
    """Write a compact Markdown run summary."""
    Path(path).write_text(
        "# Run summary\n\n"
        f"- Algorithm: {algorithm}\n"
        f"- Global environment steps: {step}\n"
        f"- Best evaluation interception rate: {best_metric:.6f}\n",
        encoding="utf-8",
    )
