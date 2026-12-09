"""Significance summary must not hardcode a 0.05 threshold (#1044)."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


def test_significance_header_has_no_fixed_threshold():
    sys.path.insert(0, str(SRC))
    try:
        import thesis_mlflow_results as tmr
    finally:
        sys.path.remove(str(SRC))
    tests = {
        "baselines": [
            {"baseline": "buy_hold", "t_test": {"p_value": 0.03, "significant": False}}
        ]
    }
    frame = tmr.format_statistical_significance_summary(tests)
    assert "Significant" in frame.columns
    assert not any("0.05" in c for c in frame.columns)
    assert frame.loc[0, "Significant"] == "No"
