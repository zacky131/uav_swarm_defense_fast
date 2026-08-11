"""Shared, read-only helpers for Stage 3 paper artifact generation."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

METHODS = {
    "f0_ippo_phaseb": "Flat IPPO",
    "c0_m1_mappo": "M1 MAPPO",
    "c1_m2_mappo": "M2 MAPPO",
    "c1_m2_actor_only": "M2 actor only",
    "s1_deepsets": "DeepSets",
    "g2_relation_distance": "Distance relation",
    "g4_reachability": "Reachability relation",
    "g5_reachability_topk": "Reachability top-k",
    "gc_flat_graph_critic": "Flat actor + graph critic",
    "gac_reachability_graph_critic": "Graph actor + graph critic",
    "magat_inspired_ppo": "MAGAT-inspired PPO",
    "casec_inspired_sparse_ppo": "CASEC-inspired sparse PPO",
    "assignment_policy": "Hungarian",
    "random": "Random",
    "random_policy": "Random",
}

PRIMARY_METHODS = [
    "f0_ippo_phaseb",
    "c0_m1_mappo",
    "c1_m2_mappo",
    "s1_deepsets",
    "g2_relation_distance",
    "g4_reachability",
    "g5_reachability_topk",
    "gc_flat_graph_critic",
    "gac_reachability_graph_critic",
    "magat_inspired_ppo",
    "casec_inspired_sparse_ppo",
]


def load_json(path: Path) -> dict[str, Any]:
    """Load one JSON object."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Write deterministic JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write dictionaries with a stable union of columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tex_escape(value: Any) -> str:
    """Escape plain table content for LaTeX."""
    text = str(value)
    for source, replacement in (
        ("\\", r"\textbackslash{}"),
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
    ):
        text = text.replace(source, replacement)
    return text


def source_entry(
    *,
    key: str,
    metric: str,
    method: str,
    training_seed: str,
    partition: str,
    source_file: str,
    source_key: str,
    aggregation: str,
    generated_artifact: str,
    value: Any,
) -> dict[str, Any]:
    """Create one manifest record for a generated number."""
    return {
        "key": key,
        "metric": metric,
        "method": method,
        "training_seed": training_seed,
        "evaluation_partition": partition,
        "source_file": source_file,
        "source_column_or_key": source_key,
        "aggregation_rule": aggregation,
        "generated_artifact": generated_artifact,
        "value": value,
    }
