"""The suite must not train into the repo's mlflow.db or output/ (#1317)."""

from __future__ import annotations

from pathlib import Path

from trading_rl.config import ExperimentConfig

_REPO = Path(__file__).resolve().parent.parent


def test_default_tracking_uri_and_log_dir_point_outside_the_repo() -> None:
    config = ExperimentConfig()
    db = Path(config.tracking.tracking_uri.removeprefix("sqlite:///"))
    assert db.is_absolute()
    assert not db.is_relative_to(_REPO)
    log_dir = Path(config.logging.log_dir)
    assert log_dir.is_absolute()
    assert not log_dir.is_relative_to(_REPO)
