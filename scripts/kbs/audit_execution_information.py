"""Generate the execution-time actor/critic information audit."""

from __future__ import annotations

import csv
import json

from scripts.kbs.final_strengthening_common import REPORT_DIR, latex_escape

FIELDS = (
    "feature_name",
    "usage",
    "classification",
    "source_in_code",
    "available_at_execution",
    "local",
    "broadcast_required",
    "global_state_leakage",
    "notes",
)


def _row(*values: str) -> dict[str, str]:
    return dict(zip(FIELDS, values, strict=True))


ROWS = [
    _row(
        "ego pose, motion, energy, active",
        "actor",
        "A",
        "observations/builder.py:56-62",
        "yes",
        "yes",
        "no",
        "no",
        "onboard state",
    ),
    _row(
        "defense-line distance",
        "actor",
        "A+C",
        "observations/builder.py:63",
        "yes",
        "yes",
        "no",
        "no",
        "ego position plus fixed line",
    ),
    _row(
        "remaining horizon",
        "actor",
        "A+C",
        "observations/builder.py:64,186",
        "yes",
        "yes",
        "no",
        "no",
        "clock plus fixed horizon",
    ),
    _row(
        "local active-defender fraction",
        "actor",
        "B",
        "observations/builder.py:81-85",
        "yes",
        "yes",
        "no",
        "no",
        "ego and locally known teammates",
    ),
    _row(
        "assigned-target-active",
        "actor",
        "D/E",
        "observations/builder.py:66-69",
        "simulator",
        "no",
        "yes",
        "yes",
        "assignment plus global active mask",
    ),
    _row(
        "role",
        "actor",
        "D",
        "observations/builder.py:67-69",
        "simulator",
        "no",
        "yes",
        "conditional",
        "mission-maintained role",
    ),
    _row(
        "teammate relative state",
        "actor",
        "B/D",
        "observations/builder.py:73-113",
        "yes",
        "partly",
        "remote tracks",
        "conditional",
        "sensing or communication adjacency",
    ),
    _row(
        "teammate active and energy",
        "actor",
        "B/D",
        "observations/builder.py:95-111",
        "yes",
        "partly",
        "remote tracks",
        "conditional",
        "shared teammate status",
    ),
    _row(
        "communication-link indicator",
        "actor",
        "D",
        "observations/builder.py:105-109",
        "yes",
        "no",
        "yes",
        "no",
        "environment adjacency",
    ),
    _row(
        "same-target indicator",
        "actor",
        "D/E",
        "observations/builder.py:90-94,110",
        "simulator",
        "no",
        "yes",
        "yes",
        "compares assignments",
    ),
    _row(
        "attacker relative state",
        "actor",
        "B",
        "observations/builder.py:115-166",
        "yes",
        "yes",
        "no",
        "no",
        "visible noisy local track",
    ),
    _row(
        "penetration time, urgency, margin",
        "actor",
        "B+C",
        "observations/builder.py:123-157",
        "yes",
        "yes",
        "no",
        "no",
        "derived from observed track",
    ),
    _row(
        "track confidence and age",
        "actor",
        "B",
        "observations/builder.py:158-159",
        "yes",
        "yes",
        "no",
        "no",
        "local tracking",
    ),
    _row(
        "attacker group ID",
        "actor",
        "E",
        "observations/builder.py:160-164",
        "simulator",
        "no",
        "yes",
        "yes",
        "read from global attacker state",
    ),
    _row(
        "visible-attacker fraction",
        "actor context",
        "B",
        "observations/builder.py:167-181",
        "yes",
        "yes",
        "no",
        "no",
        "local visible count",
    ),
    _row(
        "spawn progress",
        "actor context",
        "E",
        "observations/builder.py:182",
        "simulator",
        "no",
        "yes",
        "yes",
        "global next_spawn_index",
    ),
    _row(
        "interception fraction",
        "actor context",
        "E",
        "observations/builder.py:183",
        "simulator",
        "no",
        "yes",
        "yes",
        "global mission event",
    ),
    _row(
        "penetration fraction",
        "actor context",
        "E",
        "observations/builder.py:184",
        "simulator",
        "no",
        "yes",
        "yes",
        "global mission event",
    ),
    _row(
        "nearest visible attacker line distance",
        "actor context",
        "B+C",
        "observations/builder.py:168-186",
        "yes",
        "yes",
        "no",
        "no",
        "local tracks plus fixed line",
    ),
    _row(
        "centralized global state",
        "critic only",
        "F",
        "observations/centralized_state.py:13-49",
        "training only",
        "no",
        "no",
        "not in actor",
        "noise-free CTDE state",
    ),
]


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "kbs_execution_information_audit.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(ROWS)
    latex = [
        r"\begin{table*}[t]",
        r"\centering\scriptsize",
        r"\caption{Execution-time information audit. A: onboard; B: local sensing/tracking; C: pre-mission fixed; D: mission broadcast; E: simulator-global; F: training-only centralized.}",
        r"\label{tab:execution-information}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllllll}",
        r"\toprule",
        r"Feature & Use & Class & Local & Broadcast & Leakage & Code source \\",
        r"\midrule",
    ]
    keys = (
        "feature_name",
        "usage",
        "classification",
        "local",
        "broadcast_required",
        "global_state_leakage",
        "source_in_code",
    )
    for row in ROWS:
        latex.append(" & ".join(latex_escape(row[key]) for key in keys) + r" \\")
    latex.extend((r"\bottomrule", r"\end{tabular}}", r"\end{table*}"))
    (REPORT_DIR / "kbs_execution_information_audit.tex").write_text(
        "\n".join(latex) + "\n", encoding="utf-8"
    )
    print(json.dumps({"features": len(ROWS), "simulator_global_actor_fields": 6}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
