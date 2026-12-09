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
        patch.object(artifacts_data, "mlflow") as mlflow,
        patch.object(artifacts_data, "_log_overview_impl", MagicMock()),
    ):
        artifacts_data.log_raw_data_overview(pd.DataFrame({"a": [1]}), config)
    return mlflow.log_param.call_args.args


def test_data_source_lists_pooled_paths_not_the_ignored_data_path():
    """Issue #1001."""
    assert _logged_source("leftover.parquet", ["a.parquet", "b.parquet"]) == (
        "data_source",
        "a.parquet,b.parquet",
    )


def test_data_source_falls_back_to_data_path():
    assert _logged_source("one.parquet", None) == ("data_source", "one.parquet")
