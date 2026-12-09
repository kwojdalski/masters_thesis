"""Direction map in thesis_tables (#1034)."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


def test_max_drawdown_direction_matches_negative_storage():
    # Stored drawdowns are negative, so a larger value is the shallower one.
    sys.path.insert(0, str(SRC))
    try:
        import thesis_tables
    finally:
        sys.path.remove(str(SRC))
    assert thesis_tables.RESULTS_TABLE_HIGHER_BETTER["max_drawdown"] is True
