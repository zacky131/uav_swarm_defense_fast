"""Build and validate all lightweight paper artifacts in the foreground."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(command: list[str], root: Path) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=root, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--paper-dir", default="paper")
    parser.add_argument("--manuscript", default="manuscript_rev1.tex")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    root = Path(args.repository_root).resolve()
    paper = Path(args.paper_dir)
    python = sys.executable
    _run(
        [
            python,
            "scripts/paper/audit_paper_sources.py",
            "--repository-root",
            ".",
            "--output",
            str(paper / "generated/source_inventory.json"),
            "--report",
            str(paper / "supplementary/artifact_inventory.md"),
        ],
        root,
    )
    _run(
        [
            python,
            "scripts/paper/build_paper_tables.py",
            "--source-inventory",
            str(paper / "generated/source_inventory.json"),
            "--output-dir",
            str(paper / "tables"),
            "--numbers-json",
            str(paper / "generated/paper_numbers.json"),
            "--numbers-csv",
            str(paper / "generated/paper_numbers.csv"),
            "--manifest",
            str(paper / "generated/source_manifest.json"),
        ],
        root,
    )
    _run(
        [
            python,
            "scripts/paper/build_paper_figures.py",
            "--numbers",
            str(paper / "generated/paper_numbers.json"),
            "--source-manifest",
            str(paper / "generated/source_manifest.json"),
            "--output-dir",
            str(paper / "figures"),
        ],
        root,
    )
    _run([python, "-m", "scripts.kbs.generate_artifacts"], root)
    _run([python, "-m", "scripts.kbs.generate_final_strengthening_artifacts"], root)
    _run(
        [
            python,
            "scripts/paper/register_kbs_artifacts.py",
            "--manifest",
            str(paper / "generated/source_manifest.json"),
            "--paper-dir",
            str(paper),
        ],
        root,
    )
    validation = [
        python,
        "scripts/paper/validate_paper_numbers.py",
        "--manuscript",
        str(paper / args.manuscript),
        "--numbers",
        str(paper / "generated/paper_numbers.json"),
        "--manifest",
        str(paper / "generated/source_manifest.json"),
        "--output",
        str(paper / "generated/validation_report_rev1.md"),
    ]
    if args.strict:
        validation.append("--strict")
    _run(validation, root)
    print("Paper artifacts built from existing frozen outputs; no training/evaluation launched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
