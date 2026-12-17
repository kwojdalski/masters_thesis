"""Registry of the stages that move artifacts into the thesis snapshot.

Everything the thesis renders is supposed to come from
``thesis/qmd/results/**``, written by a handful of export scripts. Those
scripts accumulated one at a time, so there was no single place recording
what the snapshot needs, which of them had run, or when. Only two were wired
into the Quarto pre-render hook; the rest were manual and could silently go
stale -- the ``peek/*`` artifacts in particular had no freshness signal at
all.

The awkward part, and the reason this is a registry rather than a script that
runs everything in sequence, is that the stages do not share a prerequisite.
Exporting an evaluation snapshot needs the MLflow store; the ``peek``
artifacts need the prepared parquet data; the LaTeX value macros need only
the snapshot the earlier stages produced. ``mlruns/``, ``mlflow.db`` and
``data/`` are all gitignored, so on CI the first two classes cannot run at
all while the third must. A single "export everything" entry point is only
possible if each stage states what it needs and the runner skips the ones
whose inputs are absent instead of failing the build.

Stages therefore declare a :class:`Requirement` set, and
:meth:`ThesisExportRegistry.runnable` filters against what the machine
actually has. ``order`` exists for the one real dependency: stages that read
the snapshot must run after the stages that write it.

Follows the same shape as the reward, trainer and feature registries -- a
module-level dict, a classmethod ``register`` decorator, and lookup helpers.
"""

from __future__ import annotations

import sqlite3
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]


def mlflow_store_path(repo_root: Path = _REPO_ROOT) -> Path:
    """SQLite file of the MLflow store train/evaluate log to.

    Honors ``MLFLOW_TRACKING_URI`` like train/evaluate (#1949), with a
    relative path anchored at *repo_root*; ``<repo_root>/mlflow.db`` when the
    variable is unset or does not name a sqlite store.
    """
    from trading_rl.config import sqlite_store_path

    return sqlite_store_path(base=repo_root) or repo_root / "mlflow.db"


class Requirement(Enum):
    """An input a stage needs that may legitimately be absent.

    Each maps to a gitignored tree, which is exactly why absence has to be a
    skip rather than an error: a fresh clone or a CI runner has none of them.
    """

    MLFLOW = "mlflow"
    PREPARED_DATA = "prepared-data"
    # reports/peek/, written by `cli.py data preview --export`. Distinct from
    # PREPARED_DATA: the peek stage copies that scratch output rather than
    # recomputing from the prepared parquet, so having the data is not enough
    # -- the peek command must actually have been run.
    PEEK_SCRATCH = "peek-scratch"
    # data/memmap/ holds the streaming shards the feature-stats and correlation
    # stages read; data/raw/stocks/daily/ holds the MBP files the tick
    # break-even stage reads. Gating those stages on data/prepared/ ran them,
    # and crashed them, on machines with the prepared parquet but not these.
    MEMMAP_DATA = "memmap-data"
    RAW_DATA = "raw-data"
    SNAPSHOT = "snapshot"
    # EXPERIMENT_OUTPUT_DIR holding at least one <scenario>/results.json from
    # train/evaluate, or <scenario>/seed_*/results.json from a seed sweep
    # (which writes no top-level results.json). The eval stage reads only
    # these, never the MLflow store.
    EXPERIMENT_OUTPUT = "experiment-output"

    def satisfied(self, repo_root: Path = _REPO_ROOT) -> bool:
        if self is Requirement.MLFLOW:
            db = mlflow_store_path(repo_root)
            # Artifacts land in ./mlruns of the training cwd, normally the
            # repo root; next to a store set via MLFLOW_TRACKING_URI also counts.
            has_artifacts = (repo_root / "mlruns").is_dir() or (
                db.parent / "mlruns"
            ).is_dir()
            return has_artifacts and db.exists()
        if self is Requirement.PREPARED_DATA:
            return (repo_root / "data" / "prepared").is_dir()
        if self is Requirement.PEEK_SCRATCH:
            return (repo_root / "reports" / "peek").is_dir()
        if self is Requirement.MEMMAP_DATA:
            return (repo_root / "data" / "memmap").is_dir()
        if self is Requirement.RAW_DATA:
            return (repo_root / "data" / "raw" / "stocks" / "daily").is_dir()
        if self is Requirement.EXPERIMENT_OUTPUT:
            from trading_rl.config import EXPERIMENT_OUTPUT_DIR

            output_dir = repo_root / EXPERIMENT_OUTPUT_DIR
            # A seed sweep writes only seed_<N>/results.json, which the eval
            # exporter handles too; checking one level deep would skip eval
            # on a machine whose runs are all sweeps (#1787).
            return any(output_dir.glob("*/results.json")) or any(
                output_dir.glob("*/seed_*/results.json")
            )
        return (repo_root / "thesis" / "qmd" / "results").is_dir()


def _mlflow_has_experiment(repo_root: Path, name: str) -> bool:
    """Whether the MLflow store holds a non-deleted experiment called *name*."""
    db = mlflow_store_path(repo_root)
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=1)
        try:
            row = conn.execute(
                "SELECT 1 FROM experiments WHERE name = ? "
                "AND lifecycle_stage = 'active'",
                (name,),
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return False
    return row is not None


@dataclass
class StageResult:
    """Outcome of one stage: ran and succeeded, ran and failed, or skipped."""

    stage: str
    status: str  # "ok" | "failed" | "skipped" | "would-run" (dry run only)
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "skipped", "would-run")


@dataclass(frozen=True)
class Stage:
    """One artifact-producing step.

    ``command`` is run as a subprocess rather than imported because these are
    argparse scripts with their own ``main()``; ``export_all_to_thesis.py``
    already invokes ``export_eval_to_thesis.py`` this way, so the pattern is
    the existing one rather than a new one.
    """

    name: str
    description: str
    command: tuple[str, ...]
    requires: frozenset[Requirement] = field(default_factory=frozenset)
    # Stages that consume the snapshot must follow those that write it.
    # Producers sit below 50, consumers above.
    order: int = 50
    # reports/peek/ is shared by every scenario, so its existence says nothing
    # about the one directory a peek stage copies from. Naming that directory
    # lets a missing one skip the stage instead of failing the export (#1506).
    peek_dir: str | None = None
    # Same idea for the other gitignored trees: data/memmap/, data/raw/ and the
    # MLflow store are shared by every scenario, so their existence does not
    # mean the specific shards, files or experiment this stage reads exist
    # (#1527). ``input_paths`` are repo-relative and must all exist for
    # MEMMAP_DATA / RAW_DATA; ``mlflow_experiment`` must be in mlflow.db.
    input_paths: tuple[str, ...] = ()
    mlflow_experiment: str | None = None

    def _requirement_met(self, req: Requirement, repo_root: Path) -> bool:
        if req is Requirement.PEEK_SCRATCH and self.peek_dir is not None:
            return (repo_root / "reports" / "peek" / self.peek_dir).is_dir()
        if req in (Requirement.MEMMAP_DATA, Requirement.RAW_DATA) and self.input_paths:
            return all((repo_root / p).exists() for p in self.input_paths)
        if req is Requirement.MLFLOW and self.mlflow_experiment is not None:
            return req.satisfied(repo_root) and _mlflow_has_experiment(
                repo_root, self.mlflow_experiment
            )
        return req.satisfied(repo_root)

    def missing(self, repo_root: Path = _REPO_ROOT) -> list[Requirement]:
        return [
            r
            for r in sorted(self.requires, key=lambda x: x.value)
            if not self._requirement_met(r, repo_root)
        ]

    def run(
        self, repo_root: Path = _REPO_ROOT, *, dry_run: bool = False
    ) -> StageResult:
        missing = self.missing(repo_root)
        if missing:
            names = ", ".join(r.value for r in missing)
            return StageResult(self.name, "skipped", f"missing {names}")
        if dry_run:
            # Not "skipped": every requirement is met, so the stage would run.
            # Reporting it as skipped made `--dry-run --strict` exit 1 even
            # when the whole pipeline was runnable.
            return StageResult(self.name, "would-run", "dry run")
        proc = subprocess.run(  # noqa: S603 — command is a literal built in stages.py, not external input
            self.command, cwd=repo_root, capture_output=True, text=True
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            # Interpreter warnings (e.g. an unclosed sqlite connection) are
            # printed at exit, after the script's real error; skip them.
            tail = [ln for ln in tail if "Warning" not in ln] or tail
            return StageResult(
                self.name, "failed", tail[-1] if tail else f"exit {proc.returncode}"
            )
        return StageResult(self.name, "ok")


_REGISTRY: dict[str, Stage] = {}


class ThesisExportRegistry:
    """Central registry for thesis export stages."""

    @classmethod
    def register(cls, stage: Stage) -> Stage:
        """Add *stage*, rejecting a duplicate name.

        Registration is a plain call rather than a decorator: a stage is data
        (a name, a command, a requirement set), not a function body, so there
        is nothing to decorate.
        """
        if stage.name in _REGISTRY:
            raise ValueError(f"Stage already registered: {stage.name!r}")
        _REGISTRY[stage.name] = stage
        return stage

    @classmethod
    def get(cls, name: str) -> Stage:
        stage = _REGISTRY.get(name)
        if stage is None:
            raise ValueError(
                f"Unknown stage: {name!r}. Registered: {sorted(_REGISTRY)}"
            )
        return stage

    @classmethod
    def stages(cls) -> list[Stage]:
        """Every registered stage, in run order."""
        return sorted(_REGISTRY.values(), key=lambda s: (s.order, s.name))

    @classmethod
    def names(cls) -> list[str]:
        return [s.name for s in cls.stages()]

    @classmethod
    def runnable(cls, repo_root: Path = _REPO_ROOT) -> list[Stage]:
        """Stages whose inputs are all present on this machine."""
        return [s for s in cls.stages() if not s.missing(repo_root)]
