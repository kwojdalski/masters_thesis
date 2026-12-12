"""Tracking-URI resolution that does not depend on mlflow's process-global state.

MCP tools and training jobs share one process. A train/evaluate job calls
``mlflow.set_tracking_uri`` for its own store, and that call also overwrites
the ``MLFLOW_TRACKING_URI`` environment variable. Read-only tools therefore
must not read either of them lazily: the default is snapshotted at import time
(process start, before any job runs) and tools pass an explicit URI to
``MlflowClient`` instead of touching the global.
"""

from __future__ import annotations

import os

_STARTUP_ENV_URI: str | None = os.environ.get("MLFLOW_TRACKING_URI") or None


def resolve_tracking_uri(tracking_uri: str | None = None) -> str:
    """Return explicit URI, else the startup MLFLOW_TRACKING_URI, else mlflow's default."""
    if tracking_uri:
        return tracking_uri
    if _STARTUP_ENV_URI:
        return _STARTUP_ENV_URI
    try:
        from mlflow.tracking._tracking_service.utils import _get_default_tracking_uri

        return _get_default_tracking_uri()
    except Exception:  # pragma: no cover - private API moved
        import mlflow

        return mlflow.get_tracking_uri()
