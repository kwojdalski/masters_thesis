import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import validate_prepared_data


def test_per_symbol_files_are_listed_beside_bare_ones(tmp_path: Path) -> None:
    """Bare val/test files are AAPL only in pooled dirs (#1177)."""
    for name in (
        "train_prepared",
        "val_prepared",
        "val_AAPL_prepared",
        "val_MSFT_prepared",
        "test_MSFT_prepared",
    ):
        (tmp_path / f"{name}.parquet").write_bytes(b"")

    labels = list(validate_prepared_data.split_files(tmp_path))

    assert "val[MSFT]" in labels and "test[MSFT]" in labels
    assert "val" in labels and "train" in labels


def test_train_split_is_the_memmaps_not_the_staging_sample(tmp_path: Path) -> None:
    """train_prepared.parquet is a 50k-row staging frame in pooled mode (#1355)."""
    import json

    import numpy as np
    import pandas as pd

    prepared = tmp_path / "prepared"
    memmap = tmp_path / "memmap"
    prepared.mkdir()
    memmap.mkdir()
    pd.DataFrame({"a": [0.0]}).to_parquet(prepared / "train_prepared.parquet")
    files = []
    for i in range(2):
        np.save(memmap / f"{i}_train_data.npy", np.full((10, 1), i, dtype=np.float32))
        (memmap / f"{i}_columns.json").write_text(json.dumps(["a"]))
        files.append(str(memmap / f"{i}_train_data.npy"))
    (prepared / "_prepared_cache_metadata.json").write_text(
        json.dumps({"memmap_files": files})
    )

    splits = validate_prepared_data.load_splits(prepared)

    assert "train" not in splits
    assert len(splits["train[memmaps]"]) == 20


def test_all_nan_column_and_empty_split_are_reported_not_fatal() -> None:
    """analyze_column yields None statistics there; formatting must survive (#1551)."""
    import numpy as np
    import pandas as pd

    all_nan = validate_prepared_data.analyze_column(
        pd.Series([np.nan] * 5), "feature_spread"
    )
    empty = validate_prepared_data.analyze_column(pd.Series([], dtype=float), "close")

    assert all_nan["null_percentage"] == 100.0
    assert empty["null_percentage"] == 0.0
    for result in (all_nan, empty):
        text = validate_prepared_data.format_analysis_result(result)
        assert "All values null" in text
    summary = validate_prepared_data.generate_summary_report([all_nan, empty])
    assert "feature_spread: 100.00%" in summary


def _relative_memmap_cache(root: Path) -> Path:
    """Cache whose metadata lists memmaps relative to ``root`` (pre-#1948)."""
    import json

    import numpy as np
    import pandas as pd

    prepared = root / "data" / "prepared" / "x"
    memmap = root / "data" / "memmap" / "x"
    prepared.mkdir(parents=True)
    memmap.mkdir(parents=True)
    pd.DataFrame({"a": [0.0]}).to_parquet(prepared / "train_prepared.parquet")
    np.save(memmap / "0_train_data.npy", np.zeros((7, 1), dtype=np.float32))
    (memmap / "0_columns.json").write_text(json.dumps(["a"]))
    (prepared / "_prepared_cache_metadata.json").write_text(
        json.dumps({"memmap_files": ["data/memmap/x/0_train_data.npy"]})
    )
    return prepared


def test_relative_memmap_paths_resolve_from_another_cwd(
    tmp_path: Path, monkeypatch
) -> None:
    """Relative metadata entries must not depend on the cwd (#1948)."""
    prepared = _relative_memmap_cache(tmp_path / "repo")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    splits = validate_prepared_data.load_splits(prepared)

    assert "train" not in splits
    assert len(splits["train[memmaps]"]) == 7


def test_missing_memmaps_warn_instead_of_silent_fallback(
    tmp_path: Path, capsys
) -> None:
    prepared = _relative_memmap_cache(tmp_path / "repo")
    (tmp_path / "repo" / "data" / "memmap" / "x" / "0_train_data.npy").unlink()

    assert validate_prepared_data.memmap_train_sample(prepared) is None
    assert "cannot be found" in capsys.readouterr().out
