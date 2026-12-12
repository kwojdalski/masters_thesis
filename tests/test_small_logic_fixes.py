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
    monkeypatch.setattr(module, "seed_result_files", lambda _d, split=None: [0, 1, 2])
    monkeypatch.setattr(module, "_load_single", lambda p, s: (seeds[p], object()))
    mean, std, n_seeds, _ = module.load_metrics_with_seeds(Path("."), "test")
    assert mean["profit_factor"] == pytest.approx(1.15)
    assert math.isfinite(std["profit_factor"])
    assert n_seeds == 3


def test_yaml_global_detection_uses_feature_config_defaults(tmp_path):
    """Issue #920: normalize defaults to True in FeatureConfig."""
    from trading_rl.data.cache import _yaml_uses_global

    path = tmp_path / "f.yaml"
    path.write_text(
        "features:\n"
        "  - name: log_return\n"
        "    feature_type: log_return\n"
        "    normalization_method: global\n"
    )
    assert _yaml_uses_global(str(path)) is True


def test_automated_selection_override_is_honoured(tmp_path):
    """Issue #919: the flag is read after CLI overrides are merged."""
    from trading_rl.config import ExperimentConfig

    (tmp_path / "train.yaml").write_text(
        "data:\n  automated_selection: false\nenv:\n  feature_columns: [feature_a]\n"
    )
    (tmp_path / "feature_selection.yaml").write_text(
        "env:\n  feature_columns: [feature_sel]\n"
    )
    plain = ExperimentConfig.from_scenario(tmp_path)
    forced = ExperimentConfig.from_scenario(
        tmp_path, overrides=["data.automated_selection=true"]
    )
    assert plain.env.feature_columns == ["feature_a"]
    assert forced.env.feature_columns == ["feature_sel"]


def test_evaluate_keeps_earlier_splits_of_the_same_checkpoint(tmp_path):
    """Issue #941."""
    import json

    from cli.commands.evaluate_command import _merge_earlier_splits

    out = tmp_path / "results.json"
    out.write_text(json.dumps({"test": {"sharpe": 1.0}}))
    (tmp_path / "evaluated_checkpoint.json").write_text(
        json.dumps({"checkpoint": "/c.pt", "trained_steps": 10})
    )
    new = {"val": {"sharpe": 2.0}}
    assert set(_merge_earlier_splits(out, new, Path("/c.pt"), 10)) == {"test", "val"}
    # A different checkpoint must not be mixed in.
    assert set(_merge_earlier_splits(out, new, Path("/d.pt"), 10)) == {"val"}


def test_evaluate_does_not_merge_different_random_scenarios(tmp_path):
    """Issue #1293: RANDOM has no checkpoint, so identity must decide."""
    import json

    from cli.commands.evaluate_command import _merge_earlier_splits
    from trading_rl.trainers.checkpointing import record_evaluated_checkpoint

    out = tmp_path / "results.json"
    out.write_text(json.dumps({"test_AAPL": {"sharpe": 1.0}}))
    a = {"experiment_name": "random_a", "seed": 42, "config_overrides": []}
    record_evaluated_checkpoint(tmp_path, None, None, identity=a)
    new = {"val_AAPL": {"sharpe": 2.0}}
    b = {**a, "experiment_name": "random_b", "seed": 7}
    assert set(_merge_earlier_splits(out, new, None, None, identity=b)) == {"val_AAPL"}
    assert set(_merge_earlier_splits(out, new, None, None, identity=a)) == {
        "test_AAPL",
        "val_AAPL",
    }


def test_evaluate_input_split_key_names_the_symbol():
    """Issue #1404: the raw stem made collect take the date as the symbol."""
    from cli.commands.collect_results_command import _symbol_from_split_key
    from cli.commands.evaluate_command import _input_symbol

    path = Path("data/raw/AAPL/AAPL_2026-03-10_raw_mbp-10_us_hours.parquet")
    key = f"input_{_input_symbol(path)}"
    assert key == "input_AAPL"
    assert _symbol_from_split_key(key) == "AAPL"


def test_evaluate_only_rerun_keeps_other_components_of_the_split(tmp_path):
    """Issue #1294: `--only stats` on an evaluated split erased its metrics."""
    import json

    from cli.commands.evaluate_command import _merge_earlier_splits

    out = tmp_path / "results.json"
    out.write_text(json.dumps({"test": {"metrics": {"s": 1.0}, "benchmarks": {}}}))
    (tmp_path / "evaluated_checkpoint.json").write_text(
        json.dumps({"checkpoint": "/c.pt", "trained_steps": 10})
    )
    new = {"test": {"statistical_tests": {"p": 0.1}}}
    merged = _merge_earlier_splits(out, new, Path("/c.pt"), 10)
    assert merged["test"] == {
        "metrics": {"s": 1.0},
        "benchmarks": {},
        "statistical_tests": {"p": 0.1},
    }


@pytest.mark.parametrize(
    "scenario",
    [
        "pooled/foo",
        "src/configs/scenarios/pooled/foo/",
        "src/configs/scenarios/pooled/foo/train.yaml",
    ],
)
def test_scenario_path_and_name_share_an_experiment_name(scenario):
    """Issue #1387: a path argument mangled the thesis results dir."""
    from trading_rl.config import scenario_experiment_name

    assert scenario_experiment_name(scenario) == "pooled_foo"
