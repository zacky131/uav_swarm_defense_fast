"""Ensure failed Stage 4B gates cannot accidentally open sealed evidence."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def test_stage4b_remaining_launcher_stops_at_failed_gate() -> None:
    gate = json.loads(Path("reports/stage4b_release_gate.json").read_text(encoding="utf-8"))
    assert gate["proceed_to_sealed"] is False
    assert gate["stage4b_sealed_test_opened"] is False
    result = subprocess.run(
        ["bash", "scripts/run_stage4b_remaining.sh"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "scientific gate is closed" in result.stderr
