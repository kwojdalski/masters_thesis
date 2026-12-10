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
