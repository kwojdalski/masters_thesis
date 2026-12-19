"""Asset provenance metadata — write and read sidecar .meta.json files.

Every pipeline-generated asset (plot PNG, benchmark JSON/PNG, stats CSV) gets
a companion <filename>.meta.json written alongside it at save time.  The
sidecar records the git commit and UTC datetime so that Quarto chapters can
display it in debug mode.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def _git_commit() -> str:
    """Return the current HEAD commit hash.

    Not cached: long-lived processes (the MCP server, multi-run sweeps) see
    HEAD move between assets, and a process-lifetime cache stamped every later
    sidecar with a stale commit (#1575). One rev-parse per asset is cheap.
    """
    try:
        repo_root = Path(__file__).resolve().parents[3]
        git_bin = shutil.which("git") or "git"
        r = subprocess.run(  # noqa: S603 -- resolved git binary, fixed args
            [git_bin, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=repo_root,
        )
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def meta_path(asset_path: str | Path) -> Path:
    """Return the sidecar path for *asset_path* (appends .meta.json to the full name)."""
    p = Path(asset_path)
    return p.with_name(p.name + ".meta.json")


def write_asset_meta(path: str | Path, *, generator: str | None = None) -> None:
    """Write a .meta.json sidecar alongside *path*.

    Silently does nothing if the parent directory does not exist (e.g. temp dirs
    that will be deleted before the sidecar is ever read).
    """
    p = Path(path)
    if not p.parent.exists():
        return
    data: dict[str, str] = {
        "commit": _git_commit(),
        "datetime": datetime.now(UTC).isoformat(),
    }
    if generator:
        data["generator"] = generator
    meta_path(p).write_text(json.dumps(data, indent=2) + "\n")


def load_asset_meta(path: str | Path) -> dict[str, str] | None:
    """Read the .meta.json sidecar for *path*.  Returns None if absent or malformed."""
    mp = meta_path(path)
    if not mp.exists():
        return None
    try:
        meta = json.loads(mp.read_text())
    except Exception:
        return None
    if isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values()):
        return meta
    return None
