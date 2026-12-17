"""Issue #1931: periodic evaluation logged metrics the config disabled."""

from __future__ import annotations

from trading_rl.evaluation.metrics import MetricReport
from trading_rl.trainers.runtime_hooks import log_periodic_eval_metrics


class _Tracker:
    def __init__(self) -> None:
        self.logged: dict[str, float] = {}

    def log_metric(self, key: str, value: float, *, step: int | None = None) -> None:
        self.logged[key] = value


def test_periodic_eval_logs_only_enabled_metrics() -> None:
    report = MetricReport(sharpe_ratio=1.5, calmar_ratio=2.0, total_return=0.1)
    tracker = _Tracker()

    log_periodic_eval_metrics(
        tracker,
        report,
        split="val",
        step=100,
        enabled=frozenset({"sharpe_ratio", "total_return"}),
    )

    assert tracker.logged == {
        "eval_val_sharpe_ratio": 1.5,
        "eval_val_total_return": 0.1,
    }


def test_periodic_eval_without_filter_logs_every_finite_metric() -> None:
    tracker = _Tracker()
    log_periodic_eval_metrics(
        tracker, MetricReport(calmar_ratio=2.0), split="val", step=1, enabled=None
    )
    assert tracker.logged == {"eval_val_calmar_ratio": 2.0}
