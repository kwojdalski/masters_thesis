"""Asset provenance sidecars must record HEAD at write time (#1575)."""

import json
import subprocess
from types import SimpleNamespace

from trading_rl.evaluation import asset_meta


def test_sidecar_commit_follows_head_changes(tmp_path, monkeypatch) -> None:
    heads = iter(["aaaa", "bbbb"])

    def _fake_run(*args, **kwargs):
        return SimpleNamespace(returncode=0, stdout=next(heads) + "\n")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    first = tmp_path / "a.png"
    second = tmp_path / "b.png"
    asset_meta.write_asset_meta(first)
    asset_meta.write_asset_meta(second)
    assert json.loads(asset_meta.meta_path(first).read_text())["commit"] == "aaaa"
    assert json.loads(asset_meta.meta_path(second).read_text())["commit"] == "bbbb"
