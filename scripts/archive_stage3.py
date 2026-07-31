#!/usr/bin/env python
"""Hash Stage 3 and frozen-control checkpoints and build the reproducibility archive."""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HASH_REPORT = ROOT / "reports/stage3_checkpoint_hashes.sha256"
ARCHIVE_HASH_REPORT = ROOT / "reports/stage3_archive.sha256"
ARCHIVE = ROOT / "artifacts/stage3_reproducibility.tar.gz"
CHECKPOINT_NAMES = (
    "best_mission.pt",
    "best_constrained.pt",
    "best_interception.pt",
    "latest.pt",
)
RUN_FILES = (
    "manifest.json",
    "resolved_learning_config.yaml",
    "resolved_environment_config.yaml",
    "observation_layout.json",
    "training_metrics.csv",
    "evaluation_metrics.csv",
    "reports/run_summary.md",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_runs() -> list[Path]:
    result = []
    for run in sorted((ROOT / "runs").glob("stage3_*")):
        if run.is_dir() and "invalidated" not in run.name and run.name != "stage3_graph_cli_smoke":
            result.append(run)
    return result


def _frozen_baseline_checkpoints() -> list[Path]:
    run_names = [
        *[f"stage27_ippo_fixed_phaseb_full_seed{seed}" for seed in range(5)],
        *[f"mappo_fixed_seed{seed}" for seed in range(3)],
        *[f"stage27_mappo_fixed_full_transfer_seed{seed}" for seed in range(5)],
        *[f"stage27_mappo_fixed_actor_only_seed{seed}" for seed in range(5)],
    ]
    result = []
    for run_name in run_names:
        checkpoint_name = (
            "best.pt" if run_name.startswith("mappo_fixed_seed") else "best_mission.pt"
        )
        result.append(ROOT / "runs" / run_name / "checkpoints" / checkpoint_name)
    missing = [path for path in result if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"frozen baseline checkpoints are missing: {missing}")
    return result


def _relative_files() -> list[Path]:
    files: set[Path] = set()
    for run in _valid_runs():
        for relative in RUN_FILES:
            candidate = run / relative
            if not candidate.is_file():
                raise FileNotFoundError(f"required run artifact is missing: {candidate}")
            files.add(candidate.relative_to(ROOT))
        for name in CHECKPOINT_NAMES:
            candidate = run / "checkpoints" / name
            if not candidate.is_file():
                raise FileNotFoundError(f"required checkpoint is missing: {candidate}")
            files.add(candidate.relative_to(ROOT))
    for directory in (
        "src",
        "tests",
        "configs",
        "docs",
        "scripts",
        "outputs/stage3",
    ):
        root = ROOT / directory
        if not root.exists():
            continue
        for candidate in root.rglob("*"):
            if (
                candidate.is_file()
                and "__pycache__" not in candidate.parts
                and "logs" not in candidate.parts
                and not any("smoke" in part for part in candidate.parts)
                and candidate.suffix not in {".pyc", ".pyo"}
            ):
                files.add(candidate.relative_to(ROOT))
    for pattern in (
        "reports/stage3*.md",
        "reports/stage3*.png",
        "reports/stage3*.sha256",
    ):
        for candidate in ROOT.glob(pattern):
            if candidate == ARCHIVE_HASH_REPORT:
                continue
            files.add(candidate.relative_to(ROOT))
    files.update(
        {
            Path("README.md"),
            Path("README_FULL_REPRODUCTION.md"),
            Path("pyproject.toml"),
        }
    )
    return sorted(files)


def main() -> int:
    """Create stable hashes and an archive without periodic checkpoints or logs."""
    checkpoints = sorted(
        [
            path
            for run in _valid_runs()
            for name in CHECKPOINT_NAMES
            if (path := run / "checkpoints" / name).is_file()
        ]
        + _frozen_baseline_checkpoints()
    )
    HASH_REPORT.write_text(
        "\n".join(f"{_sha256(path)}  {path.relative_to(ROOT)}" for path in checkpoints) + "\n",
        encoding="utf-8",
    )
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE, "w:gz", compresslevel=6) as bundle:
        for relative in _relative_files():
            bundle.add(ROOT / relative, arcname=relative, recursive=False)
    archive_hash = _sha256(ARCHIVE)
    ARCHIVE_HASH_REPORT.write_text(
        f"{archive_hash}  {ARCHIVE.relative_to(ROOT)}\n",
        encoding="utf-8",
    )
    print(f"hashed {len(checkpoints)} checkpoints")
    print(f"archive: {ARCHIVE} ({ARCHIVE.stat().st_size} bytes)")
    print(f"archive sha256: {archive_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
