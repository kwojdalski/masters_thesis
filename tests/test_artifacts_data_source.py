"""MLflow data_source param names the files actually used."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

from trading_rl.callbacks import artifacts_data


def _logged_source(data_path, data_paths):
    config = SimpleNamespace(
        data=SimpleNamespace(data_path=data_path, data_paths=data_paths)
    )
    with (
        patch.object(artifacts_data, "_log_param_once") as log_param,
        patch.object(artifacts_data, "_log_overview_impl", MagicMock()),
    ):
        artifacts_data.log_raw_data_overview(pd.DataFrame({"a": [1]}), config)
    return log_param.call_args.args


def test_data_source_lists_pooled_paths_not_the_ignored_data_path():
    """Issue #1001."""
    assert _logged_source("leftover.parquet", ["a.parquet", "b.parquet"]) == (
        "data_source",
        "a.parquet,b.parquet",
    )


def test_data_source_falls_back_to_data_path():
    assert _logged_source("one.parquet", None) == ("data_source", "one.parquet")


def test_changed_data_source_on_resume_does_not_raise(tmp_path, monkeypatch):
    """Issue #1940: a reopened run with a differently spelled path resumes."""
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/m.db")
    mlflow.set_experiment("data_source_resume")
    df = pd.DataFrame({"a": [1]})
    with (
        patch.object(artifacts_data, "_log_overview_impl", MagicMock()),
        mlflow.start_run() as run,
    ):
        artifacts_data.log_raw_data_overview(
            df,
            SimpleNamespace(
                data=SimpleNamespace(data_path="a.parquet", data_paths=None)
            ),
        )
    with (
        patch.object(artifacts_data, "_log_overview_impl", MagicMock()),
        mlflow.start_run(run_id=run.info.run_id),
    ):
        artifacts_data.log_raw_data_overview(
            df,
            SimpleNamespace(
                data=SimpleNamespace(data_path="alt.parquet", data_paths=None)
            ),
        )

    params = mlflow.MlflowClient().get_run(run.info.run_id).data.params
    assert params["data_source"] == "a.parquet"
