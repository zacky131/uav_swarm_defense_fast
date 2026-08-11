"""Shared guards, provenance, and output helpers for the journal extension."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import torch

from uav_swarm_defense.evaluation.journal_protocol import (
    JOURNAL_PROTOCOL_VERSION,
    STAGE3_FLAT_4D12_CONFIG,
    load_journal_freeze_manifest,
)
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.seeds import require_journal_partition
from uav_swarm_defense.version import __version__

__all__ = [
    "JOURNAL_PROTOCOL_VERSION",
    "STAGE3_FLAT_4D12_CONFIG",
]

POPULATIONS = {
    "3d8a": "configs/journal_extension/population_3d8a.yaml",
    "4d12a": "configs/journal_extension/population_4d12a.yaml",
    "5d16a": "configs/journal_extension/population_5d16a.yaml",
    "6d24a": "configs/journal_extension/population_6d24a.yaml",
    "8d40a": "configs/journal_extension/population_8d40a.yaml",
}

OOD_CONDITIONS = {
    "speed_ratio": "configs/journal_extension/ood_speed_ratio.yaml",
    "wave_timing": "configs/journal_extension/ood_wave_timing.yaml",
    "split_attackers": "configs/journal_extension/ood_split_attackers.yaml",
    "apollonius": "configs/journal_extension/ood_apollonius.yaml",
    "sector_concentrated": "configs/journal_extension/ood_sector_concentrated.yaml",
    "observation_noise": "configs/journal_extension/ood_observation_noise.yaml",
    "observation_delay": "configs/journal_extension/ood_observation_delay.yaml",
    "track_dropout": "configs/journal_extension/ood_track_dropout.yaml",
}


def sha256_file(path: str | Path) -> str:
    """Hash one immutable experiment input or checkpoint."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str | None:
    """Return the current commit without mutating Git state."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


def hardware_metadata() -> dict[str, Any]:
    """Capture package, platform, Torch, and accelerator metadata."""
    return {
        "git_commit": git_commit(),
        "package_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def unique_output_directory(path: str | Path) -> Path:
    """Create a new output directory while refusing accidental artifact mixing."""
    target = Path(path)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"refusing to reuse non-empty output directory: {target}")
    target.mkdir(parents=True, exist_ok=True)
    return target


def require_partition(
    seed_file: str | Path,
    expected: str,
    freeze_manifest: str | Path | None = None,
) -> list[int]:
    """Require an exact journal partition and a freeze before protected access."""
    if expected in {"test", "ood"}:
        require_freeze_manifest(freeze_manifest)
    return require_journal_partition(seed_file, expected, freeze_manifest)  # type: ignore[arg-type]


def require_freeze_manifest(path: str | Path | None) -> dict[str, Any]:
    """Load a completed method freeze before test-like analysis."""
    return load_journal_freeze_manifest(path)


def require_mixed_checkpoint_protocol(path: str | Path, condition: str) -> None:
    """Reject protocol-v1 mixed checkpoints before creating evaluation artifacts."""
    if condition != "mixed":
        return
    checkpoint = load_checkpoint(path, "cpu")
    protocol = checkpoint.get("learning_config", {}).get("experiment_protocol")
    if protocol != JOURNAL_PROTOCOL_VERSION:
        raise ValueError(
            "mixed checkpoint is from an incompatible journal protocol: "
            f"{protocol!r}"
        )


def require_frozen_checkpoint(
    manifest_path: str | Path | None,
    condition: str,
    method: str,
    training_seed: int,
    checkpoint_sha256: str,
) -> None:
    """Require the evaluated checkpoint hash to match its frozen method and seed."""
    manifest = require_freeze_manifest(manifest_path)
    key = f"{condition}_{method}"
    entries = manifest.get("methods", {}).get(key)
    if not isinstance(entries, list):
        raise ValueError(f"freeze manifest does not contain method {key!r}")
    matching = [entry for entry in entries if entry.get("seed") == training_seed]
    if len(matching) != 1 or matching[0].get("sha256") != checkpoint_sha256:
        raise ValueError(
            f"checkpoint does not match frozen {key} training seed {training_seed}"
        )


def write_json(path: str | Path, value: Any) -> None:
    """Write deterministic finite JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
