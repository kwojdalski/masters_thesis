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


def test_nullable_features_are_numeric() -> None:
    """Float64 columns were listed as categorical (#2112)."""
    import pandas as pd

    result = validate_prepared_data.analyze_column(
        pd.Series([1.0] * 9 + [50.0, None], dtype="Float64"), "feature_x"
    )
    single = validate_prepared_data.analyze_column(
        pd.Series([1, None], dtype="Int64"), "size"
    )

    assert result["max"] == 50.0
    assert result["outliers_iqr"]["count"] == 1
    assert single["mean"] == 1.0
    assert "unique_percentage" in validate_prepared_data.analyze_column(
        pd.Series([True, False]), "flag"
    )
    assert "Numeric: 2" in validate_prepared_data.generate_summary_report(
        [result, single]
    )


def test_only_identical_values_are_constant() -> None:
    """A tiny but nonzero spread was reported as constant (#2182)."""
    import pandas as pd

    def summary(values: list[float]) -> str:
        result = validate_prepared_data.analyze_column(pd.Series(values), "x")
        return validate_prepared_data.generate_summary_report([result])

    assert "Constant columns" not in summary([0.0, 1e-11])
    assert "Constant columns (zero variance): 1" in summary([0.1, 0.1, 0.1])


def test_memmap_sample_is_capped_and_even_across_files(tmp_path: Path) -> None:
    """The cap was exceeded (#2045) and short files were oversampled (#2046)."""
    import json

    import numpy as np

    lengths = [1] * 100 + [800]
    rows = np.arange(sum(lengths), dtype=np.float32).reshape(-1, 1)
    files = []
    for i, part in enumerate(np.split(rows, np.cumsum(lengths)[:-1])):
        np.save(tmp_path / f"{i}_train_data.npy", part)
        (tmp_path / f"{i}_columns.json").write_text(json.dumps(["a"]))
        files.append(str(tmp_path / f"{i}_train_data.npy"))
    (tmp_path / "_prepared_cache_metadata.json").write_text(
        json.dumps({"memmap_files": files})
    )

    sample, n_files, total = validate_prepared_data.memmap_train_sample(
        tmp_path, max_rows=500
    )

    assert (n_files, total) == (101, 900)
    assert sample["a"].tolist() == list(range(0, 900, 2))
