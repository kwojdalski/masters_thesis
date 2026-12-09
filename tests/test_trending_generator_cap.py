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
