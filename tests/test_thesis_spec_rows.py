"""Experiment specification rows must not invent values or round fees (#1033)."""

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"
RESULTS = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "results"


def _tmr():
    # thesis_tables is imported lazily inside the function under test, so the
    # directory has to stay on sys.path for the whole test.
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    import thesis_mlflow_results as tmr

    return tmr


def _rows(monkeypatch, hp):
    tmr = _tmr()
    monkeypatch.setattr(tmr, "load_experiment_hyperparams", lambda name: hp)
    return dict(tmr.build_experiment_specification_rows("x"))


def _full_hp():
    path = next(
        RESULTS.glob(
            "pooled_td3_hft_lob_state_space_pooled_streaming_selected_dsr/latest_finished/hyperparams.json"
        )
    )
    return json.loads(path.read_text())


def test_missing_keys_render_dash_not_defaults(monkeypatch):
    hp = _full_hp()
    hp.pop("gamma", None)
    hp["policy_delay"] = None
    rows = _rows(monkeypatch, hp)
    assert rows["Discount factor"] == "—"
    assert rows["Policy delay"] == "—"
    assert rows["Target update"] != "—"


def test_small_fee_not_rounded_to_zero(monkeypatch):
    hp = _full_hp()
    hp["trading_fees"] = 1e-5
    assert "0.000" not in _rows(monkeypatch, hp)["Transaction fee"]
    hp["trading_fees"] = 0.0
    assert _rows(monkeypatch, hp)["Transaction fee"].startswith("0.000")


def test_split_row_describes_the_event_count_split(monkeypatch):
    # #1154: the split halves each file by event count; the clock midpoint
    # (17:45 UTC) is not where val ends.
    split = _rows(monkeypatch, _full_hp())["Validation/test data"]
    assert "by event count" in split
    assert "session midpoint" not in split
