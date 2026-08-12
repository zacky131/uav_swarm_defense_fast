"""Frozen paths and guards for the final two KBS experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from scripts.kbs.common import OOD_CONFIGS, ROOT, complete_evaluation
from scripts.kbs.final_strengthening_common import sha256
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.config.models import EnvironmentConfig

K1_CONFIG = Path("configs/kbs/topk_k1.yaml")
STRICT_CONFIG = Path("configs/kbs_strict_local_k1.yaml")
STRICT_BRIDGE_ENV = Path("configs/kbs/strict_local_bridge.yaml")
STRICT_FINAL_ENV = Path("configs/kbs/strict_local_final.yaml")
K1_FREEZE_JSON = Path("reports/kbs_k1_ood_freeze.json")
STRICT_PROTOCOL_JSON = Path("reports/kbs_strict_local_protocol_freeze.json")
STRICT_CHECKPOINT_FREEZE_JSON = Path("reports/kbs_strict_local_checkpoint_freeze.json")
OUTPUT_ROOT = ROOT / "outputs/kbs_final_two_issues"

OOD_LABELS = {
    "ood_population_3d8a": "3 defenders / 8 attackers",
    "ood_population_5d16a": "5 defenders / 16 attackers",
    "ood_population_6d24a": "6 defenders / 24 attackers",
    "ood_population_8d40a": "8 defenders / 40 attackers",
    "ood_dynamics": "dynamics/waves shift",
    "ood_attacker_strategies": "strategy shift",
    "ood_sector_concentration": "sector concentration",
    "ood_staggered_decoys_robustness": "observation robustness",
}


def k1_checkpoint(seed: int) -> Path:
    """Return one completed canonical k=1 selected checkpoint."""
    return ROOT / f"runs/kbs_topk_k1_final_seed{seed}/checkpoints/best_mission.pt"


def strict_run_name(phase: str, seed: int) -> str:
    """Return an immutable strict-local run name."""
    return f"kbs_strict_local_k1_{phase}_seed{seed}"


def strict_checkpoint(seed: int) -> Path:
    """Return one strict-local selected checkpoint path."""
    return ROOT / "runs" / strict_run_name("final", seed) / "checkpoints/best_mission.pt"


def strict_environment(path: str | Path) -> EnvironmentConfig:
    """Load a scenario and enable only the strict-local actor interface."""
    environment = load_config(ROOT / path)
    environment.observation.strict_local_actor = True
    return environment


def read_rows(path: str | Path) -> list[dict[str, str]]:
    """Read a CSV artifact."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def decode_row(row: dict[str, Any]) -> dict[str, Any]:
    """Decode scalars from a resume-safe evaluation CSV."""
    decoded: dict[str, Any] = {}
    for key, value in row.items():
        if value in {"True", "False"}:
            decoded[key] = value == "True"
            continue
        if isinstance(value, str) and value.startswith("["):
            try:
                decoded[key] = json.loads(value)
                continue
            except json.JSONDecodeError:
                pass
        try:
            decoded[key] = float(value)
        except (TypeError, ValueError):
            decoded[key] = value
    return decoded


def complete_or_absent(directory: Path, seeds: list[int]) -> list[dict[str, Any]] | None:
    """Return a complete unit, permit absence, and refuse ambiguous partial reuse."""
    if not directory.exists():
        return None
    rows = complete_evaluation(directory, seeds)
    if rows is None:
        raise RuntimeError(
            f"refusing incomplete evaluation directory {directory}; inspect or move it aside"
        )
    return rows


def require_hash_freeze(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    """Require a frozen JSON registry and verify every recorded file digest."""
    absolute = ROOT / path
    if not absolute.is_file():
        raise RuntimeError(f"missing freeze registry {path}; run the freeze command first")
    payload = json.loads(absolute.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(f"freeze registry {path} has unexpected {key}")
    for record in payload.get("files", []):
        source = ROOT / record["path"]
        if not source.is_file() or sha256(source) != record["sha256"]:
            raise RuntimeError(f"frozen file changed or is missing: {record['path']}")
    return payload


def all_ood_configs() -> tuple[str, ...]:
    """Expose the exact canonical OOD order."""
    return OOD_CONFIGS
