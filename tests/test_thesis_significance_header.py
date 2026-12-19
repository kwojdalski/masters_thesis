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


def test_significance_summary_keeps_symbols_apart() -> None:
    """Per-symbol tests get a Symbol column instead of being merged (#707)."""
    sys.path.insert(0, str(SRC))
    try:
        from thesis_mlflow_results import format_statistical_significance_summary
    finally:
        sys.path.remove(str(SRC))

    payload = {
        "baselines": [
            {
                "baseline": "buy_and_hold",
                "symbol": "TSLA",
                "t_test": {"p_value": 0.4, "significant": False},
            },
            {
                "baseline": "buy_and_hold",
                "symbol": "AAPL",
                "t_test": {"p_value": 0.01, "significant": True},
            },
        ]
    }
    frame = format_statistical_significance_summary(payload)
    assert list(frame["Symbol"]) == ["AAPL", "TSLA"]


def test_significance_summary_names_the_executed_test_2155() -> None:
    sys.path.insert(0, str(SRC))
    try:
        from thesis_mlflow_results import format_statistical_significance_summary
    finally:
        sys.path.remove(str(SRC))

    result = {"p_value": 0.4, "significant": False}
    payload = {
        "baselines": [
            {
                "baseline": "twap",
                "mann_whitney": {**result, "test_name": "wilcoxon_signed_rank"},
            }
        ]
    }
    frame = format_statistical_significance_summary(payload)
    assert list(frame["Test"]) == ["Wilcoxon Signed Rank"]
