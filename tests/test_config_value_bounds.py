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


@pytest.mark.parametrize("value", ["gym_trading_env.continous", None, "bogus"])
def test_unknown_env_backend_is_rejected_1669(value: str | None) -> None:
    with pytest.raises(ValueError, match="backend="):
        ExperimentConfig.from_dict({"env": {"backend": value}})


def test_known_env_backend_loads_1669() -> None:
    cfg = ExperimentConfig.from_dict({"env": {"backend": "tradingenv"}})
    assert cfg.env.backend == "tradingenv"
