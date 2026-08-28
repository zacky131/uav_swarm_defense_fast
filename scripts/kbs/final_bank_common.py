"""Immutable method and seed definitions for the prospective final bank."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.kbs.common import FINAL_ENV, ROOT, complete_evaluation
from scripts.kbs.final_strengthening_common import sha256

TRAINING_SEEDS = tuple(range(5))
FINAL_BANK_SEEDS = Path("configs/kbs/final_untouched_bank_500.json")
FINAL_BANK_FREEZE = Path("reports/kbs_final_completion/final_untouched_bank_freeze.json")
FINAL_BANK_METHOD_FREEZE = Path(
    "reports/kbs_final_completion/final_untouched_method_checkpoints.json"
)
OUTPUT_ROOT = ROOT / "outputs/kbs_final_untouched_bank"


@dataclass(frozen=True)
class FinalBankMethod:
    """One already-frozen method admitted to the prospective bank."""

    slug: str
    label: str
    config: Path
    run_template: str

    def checkpoint(self, training_seed: int) -> Path:
        """Return the immutable validation-selected checkpoint path."""
        run = self.run_template.format(seed=training_seed)
        return ROOT / "runs" / run / "checkpoints/best_mission.pt"


METHODS = {
    method.slug: method
    for method in (
        FinalBankMethod(
            "nearest_k1",
            "Canonical nearest k=1",
            Path("configs/kbs/topk_k1.yaml"),
            "kbs_topk_k1_final_seed{seed}",
        ),
        FinalBankMethod(
            "original_k2",
            "Original prespecified k=2",
            Path("configs/learning/stage3_relation_distance.yaml"),
            "stage3_relation_distance_final_seed{seed}",
        ),
        FinalBankMethod(
            "random_k1",
            "Random k=1",
            Path("configs/kbs_random_k1.yaml"),
            "kbs_random_k1_final_seed{seed}",
        ),
        FinalBankMethod(
            "shared_k1",
            "Shared-message k=1",
            Path("configs/kbs_untyped_k1.yaml"),
            "kbs_untyped_k1_final_seed{seed}",
        ),
        FinalBankMethod(
            "reachability_k1",
            "Reachability k=1",
            Path("configs/kbs/reachability_k1.yaml"),
            "kbs_reachability_k1_final_seed{seed}",
        ),
    )
}


def _committed(path: Path) -> bool:
    result = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", path.as_posix()], cwd=ROOT, check=False
    )
    untracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", path.as_posix()],
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    return result.returncode == 0 and untracked.returncode == 0


def require_final_bank_freeze() -> tuple[list[int], dict[str, Any]]:
    """Validate the committed manifest, local freeze record, and all 25 checkpoints."""
    seed_path = ROOT / FINAL_BANK_SEEDS
    freeze_path = ROOT / FINAL_BANK_FREEZE
    method_path = ROOT / FINAL_BANK_METHOD_FREEZE
    if not seed_path.is_file() or not _committed(seed_path.relative_to(ROOT)):
        raise RuntimeError(f"final-bank seed manifest must exist and be committed: {seed_path}")
    for path in (freeze_path, method_path):
        if not path.is_file():
            raise RuntimeError(f"generated final-bank freeze input is missing: {path}")
    seeds = [int(value) for value in json.loads(seed_path.read_text(encoding="utf-8"))]
    if len(seeds) != 500 or len(set(seeds)) != 500:
        raise RuntimeError("final untouched bank must contain exactly 500 unique seeds")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("manifest_sha256") != sha256(seed_path):
        raise RuntimeError("final-bank seed manifest differs from its freeze record")
    if not freeze.get("manifest_git_commit"):
        raise RuntimeError("final-bank freeze has not been sealed after commit")
    methods = json.loads(method_path.read_text(encoding="utf-8"))
    records = methods.get("checkpoints", [])
    if len(records) != len(METHODS) * len(TRAINING_SEEDS):
        raise RuntimeError("final-bank method freeze is incomplete")
    for record in records:
        checkpoint = ROOT / record["path"]
        if not checkpoint.is_file() or sha256(checkpoint) != record["sha256"]:
            raise RuntimeError(f"frozen checkpoint changed: {record['path']}")
    return seeds, methods


def complete_or_absent(directory: Path, seeds: list[int]) -> list[dict[str, Any]] | None:
    """Return a complete evaluation or refuse ambiguous partial output."""
    if not directory.exists():
        return None
    rows = complete_evaluation(directory, seeds)
    if rows is None:
        raise RuntimeError(f"refusing incomplete final-bank directory {directory}")
    return rows


__all__ = [
    "FINAL_BANK_FREEZE",
    "FINAL_BANK_METHOD_FREEZE",
    "FINAL_BANK_SEEDS",
    "FINAL_ENV",
    "METHODS",
    "OUTPUT_ROOT",
    "ROOT",
    "TRAINING_SEEDS",
    "complete_or_absent",
    "require_final_bank_freeze",
]
