import os
import sys
from pathlib import Path

import pytest
from loguru import logger

# Add src directory to Python path for imports
# This ensures tests work both from command line and VS Code test runner
src_path = Path(__file__).parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Newer MLflow versions raise instead of warning when using the filesystem
# tracking backend (the project's local default, e.g. "./mlruns"). Tests
# that exercise the training/evaluation pipeline set up an MLflow run as a
# side effect and don't care which backend is used, so opt out of the
# database-migration requirement for the test suite specifically rather
# than forcing every local dev run to configure a SQL backend.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

# A git hook (the pre-commit pytest hook) exports GIT_DIR, GIT_INDEX_FILE and
# friends. Any test that shells out to git in a tmp repo would inherit them and
# act on the real repository instead: `git init` then sets core.bare=true and
# `git config user.*` rewrites the repo identity. Drop them for the whole run.
for _var in (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_PREFIX",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CEILING_DIRECTORIES",
):
    os.environ.pop(_var, None)


@pytest.fixture(autouse=True)
def _close_mlflow_runs():
    """End runs a test left open, so the next test does not log into them.

    ``mlflow.log_metric`` starts a run implicitly, and the active run outlives a
    change of tracking URI.
    """
    yield
    mlflow = sys.modules.get("mlflow")
    while mlflow is not None and mlflow.active_run() is not None:
        mlflow.end_run()


@pytest.fixture(autouse=True)
def _reset_log_patcher():
    """Drop the "[worker i/n]" tag a data worker adds to every later log line.

    Production workers own their process; tests call them in this one.
    """
    yield
    # configure(patcher=None) leaves the old patcher in place.
    logger.configure(patcher=lambda record: None)


@pytest.fixture(scope="session")
def _hermetic_mlflow_dir(tmp_path_factory) -> Path:
    """One tmp MLflow store per session: creating it runs the migrations."""
    return tmp_path_factory.mktemp("mlflow")


@pytest.fixture(autouse=True)
def _hermetic_training_outputs(monkeypatch, tmp_path_factory, _hermetic_mlflow_dir):
    """Keep training runs out of the repo's mlflow.db, mlruns/ and output/ (#1317).

    Scenario configs set neither ``tracking.tracking_uri`` nor ``logging.log_dir``,
    so both fall back to these module-level defaults, read at config load.
    Tests that pass an explicit URI or log_dir are unaffected.
    """
    import trading_rl.config as config

    uri = f"sqlite:///{_hermetic_mlflow_dir / 'mlflow.db'}"
    monkeypatch.setattr(config, "DEFAULT_TRACKING_URI", uri)
    monkeypatch.setattr(
        config, "EXPERIMENT_OUTPUT_DIR", tmp_path_factory.mktemp("experiments")
    )
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    # A sqlite store otherwise puts new experiments' artifacts in ./mlruns/<id>,
    # where the ids collide with the real store's. MLflow has no public knob
    # for a client-side default artifact root; this env var is what
    # _get_sqlalchemy_store reads before falling back to ./mlruns.
    monkeypatch.setenv(
        "_MLFLOW_SERVER_ARTIFACT_ROOT", str(_hermetic_mlflow_dir / "artifacts")
    )
