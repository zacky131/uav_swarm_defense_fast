#!/usr/bin/env python
"""Hash Stage 2.7 checkpoints and build a compact reproducibility archive."""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HASH_REPORT = ROOT / "reports/stage27_checkpoint_hashes.sha256"
ARCHIVE = ROOT / "artifacts/stage27_reproducibility.tar.gz"
CHECKPOINT_NAMES = ("best_mission.pt", "best_interception.pt", "latest.pt")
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


def _relative_files() -> list[Path]:
    files: set[Path] = set()
    for run in sorted((ROOT / "runs").glob("stage27_*")):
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
    for directory in ("src", "tests", "configs", "scripts", "outputs/stage27"):
        for candidate in (ROOT / directory).rglob("*"):
            if (
                candidate.is_file()
                and "__pycache__" not in candidate.parts
                and candidate.suffix not in {".pyc", ".pyo"}
            ):
                files.add(candidate.relative_to(ROOT))
    for pattern in ("reports/stage27*.md", "reports/stage27*.sha256"):
        for candidate in ROOT.glob(pattern):
            if candidate.is_file():
                files.add(candidate.relative_to(ROOT))
    for name in ("README.md", "pyproject.toml"):
        files.add(Path(name))
    return sorted(files)


def main() -> int:
    """Create stable hashes and an archive without TensorBoard or periodic checkpoints."""
    checkpoints = sorted(
        path
        for run in (ROOT / "runs").glob("stage27_*")
        for name in CHECKPOINT_NAMES
        if (path := run / "checkpoints" / name).is_file()
    )
    HASH_REPORT.write_text(
        "\n".join(f"{_sha256(path)}  {path.relative_to(ROOT)}" for path in checkpoints) + "\n",
        encoding="utf-8",
    )
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE, "w:gz", compresslevel=6) as bundle:
        for relative in _relative_files():
            bundle.add(ROOT / relative, arcname=relative, recursive=False)
    print(f"hashed {len(checkpoints)} checkpoints")
    print(f"archive: {ARCHIVE} ({ARCHIVE.stat().st_size} bytes)")
    print(f"archive sha256: {_sha256(ARCHIVE)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
