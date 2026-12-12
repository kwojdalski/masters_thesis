"""Trending generator: the max_trend_length cap cannot always be honoured."""

from __future__ import annotations

from unittest.mock import MagicMock

from data_generator._trending import generate_trending_pattern


def _run(tmp_path, **kw):
    logger = MagicMock()
    generate_trending_pattern(tmp_path, "t.parquet", logger, seed=0, **kw)
    return logger


def test_warns_when_trends_cannot_cover_samples(tmp_path):
    logger = _run(tmp_path, n_samples=3000)
    assert logger.warning.called


def test_no_warning_when_cap_is_coverable(tmp_path):
    logger = _run(tmp_path, n_samples=400, n_trends=4)
    assert not logger.warning.called


def test_too_few_samples_for_min_trend_lengths_raises_clear_error(tmp_path):
    """Issue #1135."""
    import pytest

    with pytest.raises(ValueError, match="min_trend_length"):
        _run(tmp_path, n_samples=100)


def test_trending_prices_do_not_pin_to_a_floor(tmp_path):
    """Issue #1134: absolute drift drove long downtrends into a flat floor."""
    import numpy as np
    import pandas as pd

    bad = 0
    for seed in range(20):
        generate_trending_pattern(tmp_path, "t.parquet", MagicMock(), seed=seed)
        close = pd.read_parquet(tmp_path / "t.parquet")["close"].to_numpy()
        bad += int(np.isclose(close, 5000.0).sum() > 5)
    assert bad == 0


def test_long_consolidations_never_cross_zero(tmp_path):
    """Issue #1372: seed 42 at n_samples=1000 raised 'scale < 0'."""
    import pandas as pd

    for seed in (16, 37, 42, 69, 137, 164, 221):
        generate_trending_pattern(
            tmp_path, "t.parquet", MagicMock(), seed=seed, n_samples=1000
        )
        assert (pd.read_parquet(tmp_path / "t.parquet")["close"] > 0).all()
