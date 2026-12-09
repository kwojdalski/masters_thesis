"""Process-private scratch directory for artifacts uploaded to MLflow."""

from __future__ import annotations

import atexit
import shutil
import tempfile

_DIR: str | None = None


def private_tmp_dir() -> str:
    """A directory no other run shares.

    Files staged under the shared system temp dir with fixed names
    (``feature_x.png``) let one of two concurrent runs upload the other's plot,
    and the loser's unlink then failed. The basename, which MLflow keeps as the
    artifact name, is unchanged.
    """
    global _DIR
    if _DIR is None:
        _DIR = tempfile.mkdtemp(prefix="trading_rl_artifacts_")
        atexit.register(shutil.rmtree, _DIR, True)
    return _DIR
