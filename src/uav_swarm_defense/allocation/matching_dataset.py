"""Canonical fixed-capacity storage for observable joint matching decisions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def canonical_dataset_digest(arrays: dict[str, NDArray[Any]]) -> str:
    """Hash array names, shapes, dtypes, and C-order bytes deterministically."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(arrays[name])
        descriptor = json.dumps(
            [name, list(value.shape), value.dtype.str],
            separators=(",", ":"),
        ).encode()
        digest.update(len(descriptor).to_bytes(8, "little"))
        digest.update(descriptor)
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def save_matching_dataset(
    destination: str | Path,
    samples: list[dict[str, NDArray[Any] | int]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Stack, hash, and save one deterministic joint decision dataset."""
    if not samples:
        raise ValueError("matching dataset requires at least one sample")
    output = Path(destination)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite matching dataset: {output}")
    output.mkdir(parents=True)
    keys = sorted(samples[0])
    arrays = {key: np.stack([np.asarray(sample[key]) for sample in samples]) for key in keys}
    digest = canonical_dataset_digest(arrays)
    np.savez_compressed(
        output / "matching_decisions.npz",
        **arrays,  # type: ignore[arg-type]
    )
    manifest = {
        **metadata,
        "sample_count": len(samples),
        "array_schema": {
            key: {"shape": list(value.shape), "dtype": value.dtype.str}
            for key, value in arrays.items()
        },
        "canonical_sha256": digest,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "canonical.sha256").write_text(
        f"{digest}  matching_decisions.canonical\n",
        encoding="utf-8",
    )
    return manifest
