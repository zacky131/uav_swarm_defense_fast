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


def test_frozen_stage4_ood_launcher_preflights_every_output() -> None:
    script = Path("scripts/run_stage46_remaining.sh").read_text(encoding="utf-8")
    preflight_end = script.index("pids=()")
    launch = script.index("evaluate_variable_resources")
    assert preflight_end < launch
    assert '[[ -e "${output}" || -e "${receipt}" ]]' in script[:preflight_end]
    assert "exit 1" in script[:preflight_end]
