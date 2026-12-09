"""Issue #917: multi-trial runs from a YAML config keep its seed."""

from types import SimpleNamespace

import trading_rl.train_trading_agent as module


def test_multi_trial_run_passes_the_yaml_seed(monkeypatch, tmp_path):
    config = SimpleNamespace(
        seed=42,
        experiment_name="x",
        tracking=SimpleNamespace(tracking_uri=None),
        max_total_seconds=None,
    )
    seen = {}
    monkeypatch.setattr(module.ExperimentConfig, "load", staticmethod(lambda p: config))
    monkeypatch.setattr(module, "setup_mlflow_experiment", lambda *a, **k: None)
    monkeypatch.setattr(
        module, "run_multiple_experiments", lambda **kw: seen.update(kw) or "x"
    )
    module.run_experiment_from_config(str(tmp_path / "c.yaml"), n_trials=3)
    assert seen["base_seed"] == 42
