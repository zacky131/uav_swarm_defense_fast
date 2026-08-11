"""Versioned constants for the corrected journal scalability protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

JOURNAL_PROTOCOL_VERSION = "journal_scalability_v2_active_count_spacing"
STAGE3_FLAT_4D12_CONFIG = (
    "configs/journal_extension/population_4d12a_stage3_flat.yaml"
)


def load_journal_freeze_manifest(path: str | Path | None) -> dict[str, Any]:
    """Load a frozen manifest from the exact corrected journal protocol."""
    if path is None:
        raise ValueError("protected journal operation requires --freeze-manifest")
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise ValueError(f"freeze manifest does not exist: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen":
        raise ValueError("freeze manifest does not declare status=frozen")
    if manifest.get("journal_protocol_version") != JOURNAL_PROTOCOL_VERSION:
        raise ValueError(
            "freeze manifest is from an incompatible journal protocol; "
            f"expected {JOURNAL_PROTOCOL_VERSION!r}"
        )
    return manifest
