"""Hash and freeze five-seed retained methods before test/OOD access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.journal_extension.common import (
    JOURNAL_PROTOCOL_VERSION,
    hardware_metadata,
    sha256_file,
    write_json,
)
from uav_swarm_defense.learning.checkpointing import load_checkpoint

REQUIRED = {
    "fixed_distance",
    "fixed_deepsets",
    "fixed_reachability_topk",
    "fixed_m2",
    "fixed_flat_ippo",
    "mixed_distance",
    "mixed_relation_full",
    "mixed_deepsets",
    "mixed_reachability_topk",
    "mixed_m2",
    "mixed_flat_ippo",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--output", default="reports/journal_extension_v2/method_freeze.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite method freeze: {output}")
    source = Path(args.checkpoints)
    specification = json.loads(source.read_text(encoding="utf-8"))
    if set(specification) != REQUIRED:
        raise ValueError(f"checkpoint specification methods must equal {sorted(REQUIRED)}")
    resolved: dict[str, list[dict[str, object]]] = {}
    for method, entries in specification.items():
        seeds = {int(entry["seed"]) for entry in entries}
        if seeds != set(range(5)):
            raise ValueError(f"{method} requires exactly training seeds 0--4")
        resolved[method] = []
        for entry in sorted(entries, key=lambda item: int(item["seed"])):
            checkpoint = Path(str(entry["checkpoint"]))
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            if method.startswith("mixed_"):
                payload = load_checkpoint(checkpoint, "cpu")
                checkpoint_protocol = payload.get("learning_config", {}).get(
                    "experiment_protocol"
                )
                if checkpoint_protocol != JOURNAL_PROTOCOL_VERSION:
                    raise ValueError(
                        f"{method} seed {entry['seed']} uses incompatible protocol "
                        f"{checkpoint_protocol!r}"
                    )
            resolved[method].append(
                {
                    "seed": int(entry["seed"]),
                    "checkpoint": str(checkpoint.resolve()),
                    "sha256": sha256_file(checkpoint),
                }
            )
    write_json(
        output,
        {
            "status": "frozen",
            "journal_protocol_version": JOURNAL_PROTOCOL_VERSION,
            "metadata": hardware_metadata(),
            "source_specification": str(source.resolve()),
            "methods": resolved,
        },
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
