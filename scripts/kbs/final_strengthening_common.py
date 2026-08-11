"""Shared frozen definitions for the final KBS strengthening pass."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scripts.kbs.common import ROOT
from uav_swarm_defense.evaluation.statistics import descriptive_statistics

CONFIRMATORY_SEEDS = Path("configs/evaluation/kbs_confirmatory_test_seeds.json")
CONFIRMATORY_PROTOCOL = Path("reports/kbs_confirmatory_protocol.md")
FINAL_ENV = Path("configs/stage2/fixed_team_multi_wave.yaml")
FINAL_OUTPUT = ROOT / "outputs/kbs_final_strengthening"
REPORT_DIR = ROOT / "reports"
TABLE_DIR = ROOT / "paper/tables"
FIGURE_DIR = ROOT / "paper/figures"


@dataclass(frozen=True)
class FrozenMethod:
    """One frozen learned method and its five selected checkpoints."""

    slug: str
    label: str
    config: Path
    run_pattern: str

    def checkpoint(self, seed: int) -> Path:
        return ROOT / "runs" / self.run_pattern.format(seed=seed) / "checkpoints/best_mission.pt"


FROZEN_METHODS = (
    FrozenMethod(
        "flat_m2_matched",
        "Flat-M2-Curriculum-Matched",
        Path("configs/kbs/flat_m2.yaml"),
        "kbs_flat_m2_final_seed{seed}",
    ),
    FrozenMethod(
        "deepsets",
        "DeepSets",
        Path("configs/learning/stage3_deepsets.yaml"),
        "stage3_deepsets_final_seed{seed}",
    ),
    FrozenMethod(
        "distance_without_derived_threat",
        "Distance without derived threat features",
        Path("configs/kbs/distance_geometry_only_m2.yaml"),
        "kbs_distance_geometry_only_final_seed{seed}",
    ),
    FrozenMethod(
        "distance",
        "Distance Relation",
        Path("configs/learning/stage3_relation_distance.yaml"),
        "stage3_relation_distance_final_seed{seed}",
    ),
    FrozenMethod(
        "reachability_topk",
        "Reachability Top-k",
        Path("configs/learning/stage3_reachability_topk.yaml"),
        "stage3_reachability_topk_final_seed{seed}",
    ),
    FrozenMethod(
        "magat",
        "MAGAT-inspired PPO",
        Path("configs/baselines/magat_inspired_ppo.yaml"),
        "stage3_magat_inspired_final_seed{seed}",
    ),
    FrozenMethod(
        "casec",
        "CASEC-inspired sparse PPO",
        Path("configs/baselines/casec_inspired_sparse_ppo.yaml"),
        "stage3_casec_inspired_final_seed{seed}",
    ),
)


def sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: str | Path) -> Any:
    """Read JSON from a repository-relative or absolute path."""
    source = Path(path)
    if not source.is_absolute():
        source = ROOT / source
    return json.loads(source.read_text(encoding="utf-8"))


def read_csv(path: str | Path) -> list[dict[str, str]]:
    """Read a CSV artifact."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def five_seed_statistics(values: list[float], *, seed: int) -> dict[str, float]:
    """Return the canonical training-seed summary including median and IQR."""
    if len(values) != 5:
        raise ValueError(f"expected exactly five training-seed values, received {len(values)}")
    result = descriptive_statistics(values, resamples=10_000, seed=seed)
    result["median"] = float(np.median(values))
    result["iqr"] = float(np.percentile(values, 75) - np.percentile(values, 25))
    return result


def latex_escape(value: Any) -> str:
    """Escape plain generated table content."""
    translations: dict[int, str] = {
        ord("\\"): r"\textbackslash{}",
        ord("&"): r"\&",
        ord("%"): r"\%",
        ord("$"): r"\$",
        ord("#"): r"\#",
        ord("_"): r"\_",
        ord("{"): r"\{",
        ord("}"): r"\}",
    }
    return str(value).translate(translations)


def write_table(stem: str, rows: list[dict[str, Any]], caption: str, label: str) -> None:
    """Write synchronized CSV, Markdown, and LaTeX table artifacts."""
    if not rows:
        raise ValueError(f"cannot write empty table {stem}")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    for directory in (REPORT_DIR, TABLE_DIR):
        with (directory / f"{stem}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    markdown = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
        *("| " + " | ".join(str(row[field]) for field in fields) + " |" for row in rows),
    ]
    (REPORT_DIR / f"{stem}.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    latex = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{" + "l" * len(fields) + "}",
        "\\toprule",
        " & ".join(latex_escape(field.replace("_", " ")) for field in fields) + r" \\",
        "\\midrule",
    ]
    for row in rows:
        latex.append(" & ".join(latex_escape(row[field]) for field in fields) + r" \\")
    latex.extend(("\\bottomrule", "\\end{tabular}}", "\\end{table*}"))
    content = "\n".join(latex) + "\n"
    (REPORT_DIR / f"{stem}.tex").write_text(content, encoding="utf-8")
    (TABLE_DIR / f"{stem}.tex").write_text(content, encoding="utf-8")
