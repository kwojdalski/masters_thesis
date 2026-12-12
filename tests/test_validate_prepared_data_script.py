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
