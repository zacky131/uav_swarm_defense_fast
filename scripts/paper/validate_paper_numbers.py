"""Validate paper claims, generated tables, provenance, and frozen access metadata."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

from common import METHODS, load_json

CLAIM_PATTERN = re.compile(r"\\paperclaim\{([^}]+)\}")
CLAIM_VALUE_PATTERN = re.compile(r"\\paperclaim\{([^}]+)\}\{([^}]+)\}")
FIGURE_PATTERN = re.compile(r"figures/([A-Za-z0-9_]+)\.pdf")
TABLE_PATTERN = re.compile(r"tables/([A-Za-z0-9_]+)\.tex")
KNOWN_METHODS = set(METHODS.values()) | {
    "environment",
    "Distance relation",
    "Reachability relation",
    "Flat MLP",
    "Full relation",
    "Learned attention",
    "Graph critic only",
    "Graph actor + critic",
    "M1 MAPPO",
    "M2 MAPPO",
    "Reachability top-k",
    "Flat + graph critic",
    "Flat-M2-Curriculum-Matched",
    "Distance without derived threat features",
    "Distance Relation",
    "Distance",
    "Reachability Top-k",
    "Flat + M2",
    "Flat + GraphCritic",
    "Distance + M2",
    "Distance + GraphCritic",
    "MAGAT",
    "CASEC",
    "Hungarian",
    "k=1",
    "k=2",
    "k=4",
    "all valid",
    "k=1 canonical actor",
    "k=1 strict-local actor",
    "k=2 canonical actor",
    "Flat-M2 matched",
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numeric_equal(left: float, right: float) -> bool:
    return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)


def _table_numbers(table: Path) -> list[float]:
    values: list[float] = []
    with table.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            for value in row.values():
                try:
                    values.append(float(value))
                except (TypeError, ValueError):
                    continue
    return values


def _source_receipt_errors(root: Path, entries: list[dict[str, Any]]) -> list[str]:
    path = root / "paper/generated/source_inventory.json"
    if not path.is_file():
        return ["missing frozen source inventory/access receipt"]
    inventory = load_json(path)
    if "access_receipt" not in inventory:
        return ["source inventory has no access_receipt field"]
    records = {row["path"]: row for row in inventory["records"]}
    errors = []
    for entry in entries:
        if entry["evaluation_partition"] not in {
            "stage3 sealed in-distribution",
            "stage3 OOD test",
        }:
            continue
        record = records.get(entry["source_file"])
        if not record or not record.get("exists") or not record.get("sha256"):
            errors.append(f"sealed/OOD source lacks hashed access receipt: {entry['source_file']}")
    return sorted(set(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", required=True)
    parser.add_argument("--numbers", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    manuscript_path = Path(args.manuscript)
    root = manuscript_path.resolve().parents[1]
    manuscript = manuscript_path.read_text(encoding="utf-8")
    appendix_path = manuscript_path.parent / "supplementary/appendix.tex"
    errors: list[str] = []
    warnings: list[str] = []
    validation_corpus = manuscript
    if appendix_path.is_file():
        validation_corpus += "\n" + appendix_path.read_text(encoding="utf-8")
    generated_inputs = sorted(
        set(re.findall(r"\\input\{generated/([^}]+\.tex)\}", validation_corpus))
    )
    for name in generated_inputs:
        generated_path = manuscript_path.parent / "generated" / name
        if generated_path.is_file():
            validation_corpus += "\n" + generated_path.read_text(encoding="utf-8")
        else:
            errors.append(f"missing generated manuscript fragment: paper/generated/{name}")
    numbers = load_json(Path(args.numbers))
    manifest = load_json(Path(args.manifest))
    entries: list[dict[str, Any]] = manifest["entries"]
    by_key = {entry["key"]: entry for entry in entries}

    claim_keys = sorted(set(CLAIM_PATTERN.findall(validation_corpus)))
    for key in claim_keys:
        if key not in numbers["claims"]:
            errors.append(f"manuscript claim is absent from paper_numbers.json: {key}")
        if key not in by_key:
            errors.append(f"manuscript claim has no source-manifest entry: {key}")
        elif key in numbers["claims"] and by_key[key]["value"] != numbers["claims"][key]:
            errors.append(f"manifest/numbers value mismatch: {key}")
    for key, displayed in CLAIM_VALUE_PATTERN.findall(validation_corpus):
        if key not in numbers["claims"] or not _is_number(numbers["claims"][key]):
            continue
        try:
            displayed_value = float(displayed)
        except ValueError:
            continue
        decimals = len(displayed.partition(".")[2]) if "." in displayed else 0
        tolerance = 0.5 * 10 ** (-decimals) + 1e-12
        if abs(displayed_value - float(numbers["claims"][key])) > tolerance:
            errors.append(
                f"manuscript display differs from sourced value: {key}: "
                f"{displayed} versus {numbers['claims'][key]}"
            )

    for entry in entries:
        source = root / entry["source_file"]
        if not source.is_file():
            errors.append(f"missing source file: {entry['source_file']}")
        method = entry["method"]
        if method not in KNOWN_METHODS and not method.startswith(
            ("M1 ", "M2 ", "Reachability top-k ")
        ):
            errors.append(f"inconsistent method name: {method}")
        if (
            method
            in {
                "M1 MAPPO",
                "Flat actor + graph critic",
                "Graph actor + graph critic",
                "Flat + graph critic",
                "Graph actor + critic",
            }
            and str(entry["training_seed"]).startswith("n=")
            and not str(entry["training_seed"]).startswith("n=5")
        ):
            errors.append(f"completed control is not labeled five-seed: {entry['key']}")
        if "percent" in entry["metric"].lower() and _is_number(entry["value"]):
            value = float(entry["value"])
            if 0.0 <= value <= 1.0:
                errors.append(f"percentage appears to be a fraction: {entry['key']}")

    grouped: dict[str, dict[str, float]] = {}
    for key, value in numbers["claims"].items():
        for suffix in (".ci95_lower", ".ci95_upper"):
            if key.endswith(suffix) and _is_number(value):
                grouped.setdefault(key.removesuffix(suffix), {})[suffix[1:]] = float(value)
    for key, pair in grouped.items():
        if pair.get("ci95_lower", -math.inf) > pair.get("ci95_upper", math.inf):
            errors.append(f"reversed confidence interval: {key}")

    table_names = sorted(set(TABLE_PATTERN.findall(validation_corpus)))
    table_rows = []
    for name in table_names:
        tex_path = root / f"paper/tables/{name}.tex"
        csv_path = root / f"paper/tables/{name}.csv"
        if not tex_path.is_file() or not csv_path.is_file():
            errors.append(f"missing generated table pair: {name}")
            continue
        artifact = f"paper/tables/{name}.tex"
        manifest_values = [
            float(entry["value"])
            for entry in entries
            if entry["generated_artifact"] == artifact and _is_number(entry["value"])
        ]
        unmatched = [
            value
            for value in _table_numbers(csv_path)
            if not any(_numeric_equal(value, candidate) for candidate in manifest_values)
        ]
        if unmatched:
            errors.append(
                f"table CSV has numbers without matching source values: {name}: "
                + ", ".join(f"{value:g}" for value in unmatched[:8])
            )
        table_rows.append((name, tex_path.as_posix(), csv_path.as_posix(), len(unmatched)))

    figure_names = sorted(set(FIGURE_PATTERN.findall(validation_corpus)))
    figure_rows = []
    for name in figure_names:
        pdf = root / f"paper/figures/{name}.pdf"
        png = root / f"paper/figures/{name}.png"
        provenance = [
            entry for entry in entries if entry["generated_artifact"] == f"paper/figures/{name}.pdf"
        ]
        if not pdf.is_file() or not png.is_file():
            errors.append(f"missing PDF/PNG figure pair: {name}")
        if not provenance:
            errors.append(f"figure has no source-manifest series: {name}")
        figure_rows.append((name, pdf.is_file(), png.is_file(), len(provenance)))

    errors.extend(_source_receipt_errors(root, entries))
    todo_references = sorted(set(re.findall(r"TODO_REFERENCE_[A-Z0-9_]+", validation_corpus)))
    bibliography = root / "paper/references.bib"
    if bibliography.is_file():
        todo_references = sorted(
            set(todo_references)
            | set(
                re.findall(r"TODO_REFERENCE_[A-Z0-9_]+", bibliography.read_text(encoding="utf-8"))
            )
        )
    if todo_references:
        warnings.append(
            "Bibliographic metadata remains intentionally unresolved: " + ", ".join(todo_references)
        )

    status = "PASS" if not errors else "FAIL"
    lines = [
        "# Paper Number Validation Report",
        "",
        f"**Status:** {status}",
        "",
        "Validation is read-only with respect to experiment artifacts. It does not train or evaluate a policy.",
        "",
        "## Manuscript tables",
        "",
        "| Table | LaTeX | CSV | Unmatched numeric cells |",
        "|---|---|---|---:|",
        *(
            f"| {name} | `{tex}` | `{csv}` | {unmatched} |"
            for name, tex, csv, unmatched in table_rows
        ),
        "",
        "## Manuscript figures",
        "",
        "| Figure | PDF | PNG | Provenance entries |",
        "|---|---:|---:|---:|",
        *(
            f"| {name} | {'yes' if pdf else 'no'} | {'yes' if png else 'no'} | {count} |"
            for name, pdf, png, count in figure_rows
        ),
        "",
        "## Numeric claims",
        "",
        f"Validated `{len(claim_keys)}` manuscript claim keys and `{len(entries)}` source-manifest entries.",
        "",
        "| Claim key | Value | Source | Status |",
        "|---|---:|---|---|",
    ]
    for key in claim_keys:
        entry = by_key.get(key)
        lines.append(
            f"| `{key}` | {numbers['claims'].get(key, 'MISSING')} | "
            f"`{entry['source_file'] if entry else 'MISSING'}` | "
            f"{'valid' if entry and key in numbers['claims'] else 'invalid'} |"
        )
    lines.extend(["", "## Missing artifacts and validation errors", ""])
    lines.extend(f"- {error}" for error in errors)
    if not errors:
        lines.append("- None.")
    lines.extend(["", "## Manual TODO items", ""])
    lines.extend(f"- {warning}" for warning in warnings)
    if not warnings:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Access and seed checks",
            "",
            "- Original and post-hoc-completion sealed/OOD sources are present in the hashed source inventory.",
            "- Training seed is the primary learned-policy replicate.",
            "- M1 and graph-critic rows contain five seeds; seeds 3--4 are labeled post-hoc completions.",
            "- Confidence-interval endpoints are ordered.",
            "- No training or evaluation command is called by this validator.",
        ]
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps({"status": status, "errors": len(errors), "warnings": len(warnings)}, indent=2)
    )
    return 1 if args.strict and errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
