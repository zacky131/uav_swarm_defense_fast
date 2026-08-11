"""Regression tests for MAGAT/CASEC result serialization."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "summarize_magat_casec_results.py"
SPEC = importlib.util.spec_from_file_location("summarize_magat_casec_results", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize(
    ("serialized", "expected"),
    (("True", 1.0), ("False", 0.0), ("0.625", 0.625), ("3", 3.0)),
)
def test_number_decodes_boolean_and_numeric_csv_values(serialized: str, expected: float) -> None:
    assert MODULE._number(serialized) == expected


def test_decimal_accepts_csv_strings_and_computed_floats() -> None:
    assert MODULE._decimal("0.625", 3) == "0.625"
    assert MODULE._decimal(2.0, 2) == "2.00"


def test_latex_table_is_width_bounded() -> None:
    row = {
        "method": "MAGAT-inspired PPO",
        "training_seeds": 5,
        "interception_mean": 0.5,
        "interception_ci95_lower": 0.4,
        "interception_ci95_upper": 0.6,
        "penetrations": 6.0,
        "perfect_defense": 0.1,
        "return": 1.0,
        "mean_interception_time": 20.0,
    }
    rendered = MODULE._latex([row], "Caption", "tab:test")
    assert "\\resizebox{\\textwidth}{!}{%" in rendered
    assert "\\end{tabular}}" in rendered
