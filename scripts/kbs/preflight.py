"""Read-only preflight for the KBS missing-links study."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import torch
import yaml

from scripts.kbs.common import (
    BRIDGE_ENV,
    COMMON_TEST_SEEDS,
    CONDITIONS,
    FINAL_ENV,
    OOD_SEEDS,
    ROOT,
    VALIDATION_SEEDS,
    complete_run,
    load_seeds,
    run_name,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _run_status(condition: str, seed: int) -> dict[str, str]:
    result: dict[str, str] = {}
    for phase, steps in (("bridge", 200_000), ("final", 500_000)):
        name = run_name(condition, phase, seed)
        try:
            result[phase] = "complete" if complete_run(name, steps) else "missing"
        except RuntimeError as error:
            result[phase] = f"incomplete: {error}"
    return result


def main() -> int:
    protocol_path = ROOT / "configs/kbs_canonical_protocol.yaml"
    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    checks = {
        ROOT / BRIDGE_ENV: protocol["environment"]["bridge_sha256"],
        ROOT / FINAL_ENV: protocol["environment"]["final_sha256"],
        ROOT / VALIDATION_SEEDS: protocol["validation"]["seed_file_sha256"],
        ROOT / COMMON_TEST_SEEDS: protocol["test"]["common_test_seed_file_sha256"],
        ROOT / OOD_SEEDS: protocol["test"]["ood_seed_file_sha256"],
        ROOT / protocol["training"]["reference_learning_config"]: protocol["training"][
            "reference_learning_config_sha256"
        ],
    }
    mismatches = [
        str(path.relative_to(ROOT))
        for path, expected in checks.items()
        if not path.is_file() or _sha256(path) != expected
    ]
    partitions = {
        "validation": load_seeds(VALIDATION_SEEDS),
        "common_test": load_seeds(COMMON_TEST_SEEDS),
        "ood": load_seeds(OOD_SEEDS),
    }
    overlap = {
        f"{left}__{right}": sorted(set(partitions[left]) & set(partitions[right]))
        for index, left in enumerate(partitions)
        for right in list(partitions)[index + 1 :]
    }
    runs = {
        condition: {str(seed): _run_status(condition, seed) for seed in range(5)}
        for condition in CONDITIONS
    }
    payload = {
        "status": "ready" if not mismatches and not any(overlap.values()) else "failed",
        "repository_root": str(ROOT),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "canonical_protocol": str(protocol_path.relative_to(ROOT)),
        "hash_mismatches": mismatches,
        "seed_partition_overlap": overlap,
        "missing_link_runs": runs,
        "note": "This command is read-only and does not launch training or evaluation.",
    }
    print(json.dumps(payload, indent=2))
    return 0 if payload["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
