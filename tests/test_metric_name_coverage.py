"""Every MetricReport field must be selectable through ``metrics.enabled`` (#1764)."""

from __future__ import annotations

import dataclasses

from trading_rl.config import ExperimentConfig
from trading_rl.constants import MetricName
from trading_rl.evaluation.metrics import MetricReport


def test_every_metric_report_field_has_a_metric_name() -> None:
    fields = {f.name for f in dataclasses.fields(MetricReport)}
    assert fields == {m.value for m in MetricName}


def test_default_metrics_keep_trade_counts_and_sample_flags() -> None:
    report = MetricReport(
        total_return=0.1,
        n_trades=318.0,
        pct_neutral=0.3,
        sample_too_short_to_annualize=1.0,
        downside_bars=262.0,
        n_bars=500.0,
    )
    enabled = ExperimentConfig().metrics.enabled_set

    out = report.to_filtered_dict(enabled)

    assert out["n_trades"] == 318.0
    assert out["pct_neutral"] == 0.3
    assert out["sample_too_short_to_annualize"] == 1.0
    assert out["downside_bars"] == 262.0
    assert out["n_bars"] == 500.0


def test_n_trades_can_be_enabled_from_config() -> None:
    cfg = ExperimentConfig.from_dict({"metrics": {"enabled": ["n_trades"]}})

    assert cfg.metrics.enabled_set == frozenset({"n_trades"})
