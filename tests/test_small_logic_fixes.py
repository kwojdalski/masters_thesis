"""Regression tests for small logic fixes (#936, #947, #950)."""

import importlib.util
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[1]


def test_val_size_guardrail_skips_null_train_size():
    """Issue #936: train_size: null must not raise inside the check."""
    from trading_rl.config import ExperimentConfig
    from trading_rl.config_guardrails_checks import (
        _check_val_size_much_smaller_than_train,
    )

    config = ExperimentConfig()
    config.data.train_size = None
    config.data.validation_size = 5000
    assert _check_val_size_much_smaller_than_train(config) is None


def test_filter_active_lob_routes_options_to_their_stage():
    """Issue #947: the documented call raised TypeError."""
    from trading_rl.data.lob_filters import filter_active_lob

    df = pd.DataFrame(
        {
            "bid_px_00": [100.0, 100.0, 100.1],
            "ask_px_00": [100.2, 100.2, 100.3],
            "bid_sz_00": [5, 5, 6],
            "ask_sz_00": [5, 5, 7],
        }
    )
    out = filter_active_lob(df, levels=1, min_spread_bps=0.5, max_spread_bps=50.0)
    assert len(out) == 2
    with pytest.raises(TypeError, match="unexpected options"):
        filter_active_lob(df, levels=1, no_such_option=1)


def test_h3_seed_aggregation_drops_non_finite_seeds(monkeypatch):
    """Issue #950: one inf seed must not make the mean inf and the std nan."""
    sys.path.insert(0, str(_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "h3_report", _ROOT / "scripts" / "h3_feature_sensitivity_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seeds = [
        {"profit_factor": math.inf},
        {"profit_factor": 1.2},
        {"profit_factor": 1.1},
    ]
    monkeypatch.setattr(module, "seed_result_files", lambda _d: [0, 1, 2])
    monkeypatch.setattr(module, "_load_single", lambda p, s: (seeds[p], object()))
    mean, std, n_seeds, _ = module.load_metrics_with_seeds(Path("."), "test")
    assert mean["profit_factor"] == pytest.approx(1.15)
    assert math.isfinite(std["profit_factor"])
    assert n_seeds == 3
