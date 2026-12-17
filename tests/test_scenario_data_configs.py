"""Scenario splits must fit the data their declared generator config produces.

``data.data_config`` is never read by training; it only documents which
generator config wrote ``data.data_path``. These checks keep the two in step,
so a shipped scenario does not crash in data preparation (#1688-#1690).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_DIR = REPO_ROOT / "src" / "configs" / "scenarios"


def _load(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _generated_rows(data_config: Path) -> int | None:
    """Row count a generator config produces, or None if it does not say."""
    gen = _load(data_config).get("data_generator") or {}
    for key in ("n_samples", "n_events"):
        if gen.get(key):
            return int(gen[key])
    if gen.get("n_periods") and gen.get("samples_per_period"):
        return int(gen["n_periods"]) * int(gen["samples_per_period"])
    return None


def _scenarios_with_data_config() -> list[tuple[str, dict]]:
    out = []
    for train_yaml in sorted(SCENARIOS_DIR.rglob("train.yaml")):
        data = _load(train_yaml).get("data") or {}
        if data.get("data_config"):
            out.append((str(train_yaml.parent.relative_to(SCENARIOS_DIR)), data))
    return out


@pytest.mark.parametrize(
    ("scenario", "data"),
    _scenarios_with_data_config(),
    ids=[s for s, _ in _scenarios_with_data_config()],
)
def test_split_fits_generated_rows(scenario: str, data: dict) -> None:
    n_rows = _generated_rows(REPO_ROOT / data["data_config"])
    if n_rows is None:
        pytest.skip(f"{data['data_config']} does not state its row count")
    train = data.get("train_size")
    if train is None:
        pytest.skip("no explicit train_size")
    assert train < n_rows, f"{scenario}: train_size {train} >= {n_rows} rows"
    val = data.get("validation_size")
    if val is not None:
        assert train + val < n_rows, (
            f"{scenario}: train_size + validation_size {train + val} leaves no "
            f"test rows of {n_rows}"
        )


def test_shared_data_path_has_one_data_config() -> None:
    """#1691: a shared file cannot come from two generator configs.

    Otherwise what a scenario trains on depends on which sibling generated
    the file last.
    """
    configs_by_path: dict[str, set[str]] = {}
    for _scenario, data in _scenarios_with_data_config():
        if data.get("data_path"):
            path = str(Path(data["data_path"]))
            configs_by_path.setdefault(path, set()).add(data["data_config"])
    conflicts = {p: c for p, c in configs_by_path.items() if len(c) > 1}
    assert not conflicts, f"data_path shared across data configs: {conflicts}"
