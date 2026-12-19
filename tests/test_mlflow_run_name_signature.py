"""Issue #1839: fresh-run names must not depend on the clock."""

from __future__ import annotations

import datetime

from trading_rl.callbacks.mlflow_callback import MLflowTrainingCallback
from trading_rl.config import ExperimentConfig


def test_run_name_ignores_clock_derived_download_since() -> None:
    a = ExperimentConfig()
    b = ExperimentConfig()
    b.data.download_since = a.data.download_since + datetime.timedelta(seconds=1)

    assert MLflowTrainingCallback._default_run_name(
        "exp", a
    ) == MLflowTrainingCallback._default_run_name("exp", b)


def test_run_name_still_tracks_other_config_changes() -> None:
    a = ExperimentConfig()
    names = set()
    for path in ("a.parquet", "b.parquet", "c.parquet", "d.parquet"):
        cfg = ExperimentConfig()
        cfg.data.download_since = a.data.download_since
        cfg.data.data_path = path
        names.add(MLflowTrainingCallback._default_run_name("exp", cfg))

    assert len(names) > 1
