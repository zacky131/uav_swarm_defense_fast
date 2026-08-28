"""Stage 4 frozen-baseline provenance regression."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def test_stage3_checkpoint_immutability_manifest() -> None:
    manifest_path = Path("reports/stage4_frozen_baseline_manifest.json")
    if not manifest_path.is_file():
        pytest.skip("generated Stage 4 checkpoint manifest is not included in a code-only clone")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["stage3_source_tag"] == "stage3-v0.3.0"
    assert manifest["stage3_source_commit"] == ("dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5")
    assert manifest["checkpoint_count"] >= 30
    for record in manifest["learned_baselines"]:
        checkpoint = Path(record["checkpoint_path"])
        if not checkpoint.is_file():
            pytest.skip("generated frozen checkpoints are not included in a code-only clone")
        assert _sha256(checkpoint) == record["sha256"]
