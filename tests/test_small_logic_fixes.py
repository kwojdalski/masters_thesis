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
    monkeypatch.setattr(
        module,
        "_load_single",
        lambda p, s: (seeds[p], module.SplitEntry({}, "pooled", [])),
    )
    mean, std, n_seeds, _, _ = module.load_metrics_with_seeds(Path("."), "test")
    assert mean["profit_factor"] == pytest.approx(1.15)
    assert math.isfinite(std["profit_factor"])
    assert n_seeds == 3


def test_h3_single_finite_seed_reports_no_std(monkeypatch):
    """Issue #1478: one finite seed value must not print as a zero spread."""
    sys.path.insert(0, str(_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "h3_report", _ROOT / "scripts" / "h3_feature_sensitivity_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seeds = [{"profit_factor": 1.8}, {"profit_factor": math.inf}]
    monkeypatch.setattr(module, "seed_result_files", lambda _d, split=None: [0, 1])
    monkeypatch.setattr(
        module,
        "_load_single",
        lambda p, s: (seeds[p], module.SplitEntry({}, "pooled", [])),
    )
    mean, std, n_seeds, _, _ = module.load_metrics_with_seeds(Path("."), "test")
    assert mean["profit_factor"] == pytest.approx(1.8)
    assert "profit_factor" not in std
    assert n_seeds == 2


def test_h3_subset_mean_is_marked_with_its_seed_count(monkeypatch):
    """Issue #1864: a mean over 2 of 3 seeds must not read as a 3-seed mean."""
    from rich.console import Console

    sys.path.insert(0, str(_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "h3_report", _ROOT / "scripts" / "h3_feature_sensitivity_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seeds = [
        {"profit_factor": 1.1, "sharpe_ratio": 0.1},
        {"profit_factor": None, "sharpe_ratio": 0.2},
        {"profit_factor": 1.5, "sharpe_ratio": 0.3},
    ]
    monkeypatch.setattr(module, "seed_result_files", lambda _d, split=None: [0, 1, 2])
    monkeypatch.setattr(
        module,
        "_load_single",
        lambda p, s: (seeds[p], module.SplitEntry({}, "pooled", [])),
    )
    _, _, n_seeds, _, counts = module.load_metrics_with_seeds(Path("."), "test")
    assert n_seeds == 3
    assert counts == {"profit_factor": 2, "sharpe_ratio": 3}

    console = Console(width=400, record=True)
    table = module.build_report_table(
        [{"label": "arm", "log_dir": "."}], "test", console
    )
    console.print(table)
    text = console.export_text()
    assert "1.300 ±0.283 (n=2)" in text
    assert "0.200 ±0.100 (n=" not in text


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


def test_automated_selection_without_selection_file_fails_1810(tmp_path):
    """Issue #1810: a missing feature_selection.yaml must not be skipped."""
    import pytest

    from trading_rl.config import ExperimentConfig

    (tmp_path / "train.yaml").write_text(
        "data:\n  automated_selection: true\nenv:\n  feature_columns: [feature_a]\n"
    )
    with pytest.raises(FileNotFoundError, match=r"feature_selection\.yaml"):
        ExperimentConfig.from_scenario(tmp_path)
    with pytest.raises(ValueError, match=r"data\.automated_selection"):
        ExperimentConfig.from_yaml(tmp_path / "train.yaml")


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


def test_dev_overrides_leave_room_for_optimization():
    from masters_thesis.experiments import _dev_overrides

    assert _dev_overrides(2000) == [
        "training.max_steps=2000",
        "training.init_rand_steps=200",
    ]
    assert "training.init_rand_steps=1" in _dev_overrides(5)


def test_dev_overrides_cap_rather_than_replace_configured_budgets():
    """#1680: --dev must not raise a smaller budget or drop explicit warmups."""
    from masters_thesis.experiments import _dev_overrides

    debug_set = ["training.max_steps=1000", "training.init_rand_steps=100"]
    assert _dev_overrides(2000, debug_set) == ["training.max_steps=1000"]
    assert _dev_overrides(300, debug_set) == ["training.max_steps=300"]
    # The last occurrence wins, as in OmegaConf: here the user's CLI value.
    cli = [*debug_set, "training.max_steps=999", "training.init_rand_steps=50"]
    assert _dev_overrides(2000, cli) == ["training.max_steps=999"]
    assert _dev_overrides(2000, ["training.max_steps=500"]) == [
        "training.max_steps=500",
        "training.init_rand_steps=50",
    ]
    assert _dev_overrides(2000, []) == _dev_overrides(2000)


def test_experiment_name_outside_scenarios_tree(tmp_path):
    from trading_rl.config import _derive_experiment_name

    d = tmp_path / "my_td3"
    assert _derive_experiment_name(d) == "my_td3"
    assert _derive_experiment_name(d / "train.yaml") == "my_td3"
    assert _derive_experiment_name(d / "evaluate.yaml") == "my_td3"


def test_experiment_name_keeps_dots_and_uses_last_scenarios_dir():
    from pathlib import Path

    from trading_rl.config import _derive_experiment_name

    p = Path("/home/u/scenarios/repo/src/configs/scenarios/pooled/td3_fee_0.5bp")
    assert _derive_experiment_name(p) == "pooled_td3_fee_0.5bp"
    assert _derive_experiment_name(p / "train.yaml") == "pooled_td3_fee_0.5bp"


def test_mlflow_params_null_train_size_without_memmap():
    import pandas as pd

    from trading_rl.config import ExperimentConfig, MLflowCallbackParams

    cfg = ExperimentConfig()
    cfg.data.memmap_dir = None
    cfg.data.train_size = None

    class _DS:
        train_df = pd.DataFrame({"a": range(100)})

    params = MLflowCallbackParams.from_config(cfg, _DS())
    assert params.total_episodes >= 1


def test_evaluate_does_not_merge_entries_of_different_input_files(tmp_path):
    """Issue #1528: one input_<SYMBOL> key must not mix two day files."""
    import json

    from cli.commands.evaluate_command import _merge_earlier_splits

    out = tmp_path / "results.json"
    out.write_text(
        json.dumps(
            {"input_AAA": {"source_file": "/d1.parquet", "benchmarks": {"b": 1}}}
        )
    )
    (tmp_path / "evaluated_checkpoint.json").write_text(
        json.dumps({"checkpoint": "/c.pt", "trained_steps": 10})
    )
    other = {"input_AAA": {"source_file": "/d2.parquet", "metrics": {"m": 2}}}
    assert _merge_earlier_splits(out, other, Path("/c.pt"), 10) == other
    same = {"input_AAA": {"source_file": "/d1.parquet", "metrics": {"m": 2}}}
    merged = _merge_earlier_splits(out, same, Path("/c.pt"), 10)
    assert merged["input_AAA"]["benchmarks"] == {"b": 1}


def test_pooled_split_rows_sums_all_symbols_capped(tmp_path):
    """Issue #1531: pooled val/test rows share the all-symbol train basis."""
    from types import SimpleNamespace

    import pandas as pd

    from trading_rl.pipeline.evaluation import _pooled_split_rows

    for sym, n in (("AAA", 10), ("BBB", 4)):
        pd.DataFrame({"a": range(n)}).to_parquet(
            tmp_path / f"val_{sym}_prepared.parquet"
        )
    cfg = SimpleNamespace(
        prepared_data_dir=str(tmp_path),
        val_data_paths=["x/AAA/AAA_d1.parquet", "x/BBB/BBB_d1.parquet"],
        validation_size=6,
        test_size=None,
    )
    assert _pooled_split_rows(cfg, "val") == 6 + 4
    assert _pooled_split_rows(cfg, "test") is None


def test_random_split_rollout_is_reseeded_before_evaluate(monkeypatch):
    """Issue #1532: RANDOM rollouts must not depend on leftover RNG state."""
    from types import SimpleNamespace

    import pandas as pd
    import torch

    from trading_rl.pipeline import evaluation as ev

    seen = []

    class Stop(Exception):
        pass

    class FakeTrainer:
        def evaluate(self, *a, **k):
            seen.append(torch.rand(1).item())
            raise Stop

    ctx = SimpleNamespace(max_steps=5, df=pd.DataFrame({"a": [1, 2, 3]}), env=None)
    monkeypatch.setattr(ev, "build_evaluation_context_for_split", lambda **k: ctx)
    monkeypatch.setattr(
        ev.MLflowTrainingCallback,
        "save_observation_sample_artifact",
        lambda **k: "p",
    )
    cfg = SimpleNamespace(
        seed=7, logging=SimpleNamespace(log_dir="unused_eval_seed_test")
    )
    for _ in range(2):
        torch.rand(5)  # leftover state differs between calls
        try:
            ev.evaluate_split(
                split="val",
                split_df=pd.DataFrame({"a": [1, 2, 3]}),
                trainer=FakeTrainer(),
                config=cfg,
                algorithm="RANDOM",
                logs={},
                logger=SimpleNamespace(
                    info=lambda *a, **k: None, warning=lambda *a, **k: None
                ),
            )
        except Stop:
            pass
    assert len(seen) == 2 and seen[0] == seen[1]


def test_evaluate_input_metrics_table_shows_input_symbol():
    """Issue #1929: --input splits showed the config's validation symbols."""
    from cli.commands.evaluate_command import _split_symbols

    kwargs = {"train_symbols": ["TRAIN"], "val_symbols": ["SINE/WAVE"]}
    path = Path("data/MSFT_2026-03-02.parquet")
    assert _split_symbols(
        "input_MSFT", per_symbol_sym=None, data_path=path, **kwargs
    ) == ["MSFT"]
    assert _split_symbols("val", per_symbol_sym=None, data_path=None, **kwargs) == [
        "SINE/WAVE"
    ]
    assert _split_symbols("train", per_symbol_sym=None, data_path=None, **kwargs) == [
        "TRAIN"
    ]


def test_evaluate_uses_configured_plot_settings():
    """Issue #1927: evaluate ignored training.max_plot_points and the MA window."""
    from cli.commands.evaluate_command import _plot_settings
    from trading_rl.config import ExperimentConfig

    config = ExperimentConfig()
    config.training.max_plot_points = 50
    config.training.show_allocation_ma = False
    config.training.allocation_ma_window = 7
    assert _plot_settings(config) == {
        "max_plot_points": 50,
        "show_allocation_ma": False,
        "allocation_ma_window": 7,
    }
