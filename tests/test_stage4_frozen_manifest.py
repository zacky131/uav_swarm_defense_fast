"""Stage 4 frozen-baseline provenance regression."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def test_stage3_checkpoint_immutability_manifest() -> None:
    manifest = json.loads(
        Path("reports/stage4_frozen_baseline_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["stage3_source_tag"] == "stage3-v0.3.0"
    assert manifest["stage3_source_commit"] == ("dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5")
    assert manifest["checkpoint_count"] >= 30
    for record in manifest["learned_baselines"]:
        checkpoint = Path(record["checkpoint_path"])
        assert checkpoint.is_file()
        assert _sha256(checkpoint) == record["sha256"]
