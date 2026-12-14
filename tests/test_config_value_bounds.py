"""Config-load bounds for fields that consumers misread when out of range."""

from __future__ import annotations

import pytest

from trading_rl.config import ExperimentConfig


def test_negative_warmup_rows_is_rejected_1666() -> None:
    with pytest.raises(ValueError, match="warmup_rows"):
        ExperimentConfig.from_dict({"data": {"warmup_rows": -300}})


@pytest.mark.parametrize("value", [0, 300, None])
def test_valid_warmup_rows_loads_1666(value: int | None) -> None:
    cfg = ExperimentConfig.from_dict({"data": {"warmup_rows": value}})
    assert cfg.data.warmup_rows == value
