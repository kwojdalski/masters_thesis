"""experiments()/artifacts() must not create a missing sqlite store (#1988)."""

from __future__ import annotations

import pytest

import mcp_server.server as server


@pytest.mark.parametrize("tool", ["experiments", "artifacts"])
def test_missing_sqlite_store_is_reported_not_created(tmp_path, tool: str) -> None:
    db = tmp_path / "mlfow_typo.db"
    fn = getattr(getattr(server, tool), "fn", getattr(server, tool))

    result = fn(tracking_uri=f"sqlite:///{db}")

    assert result["ok"] is False
    assert "not found" in result.get("error", "") + result["output"]
    assert not db.exists()


def test_existing_sqlite_store_still_lists(tmp_path) -> None:
    from mlflow.tracking import MlflowClient

    db = tmp_path / "mlflow.db"
    uri = f"sqlite:///{db}"
    MlflowClient(tracking_uri=uri).create_experiment("probe_exp")
    fn = getattr(server.experiments, "fn", server.experiments)

    result = fn(tracking_uri=uri)

    assert result["ok"] is True
    assert "probe_exp" in result["output"]
