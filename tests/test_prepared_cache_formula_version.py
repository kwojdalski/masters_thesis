"""Prepared-splits cache signature follows FORMULA_VERSION (#972)."""

from trading_rl.config import ExperimentConfig
from trading_rl.data.cache import _config_cache_signature
from trading_rl.features import create_default_pipeline
from trading_rl.features.registry import FeatureRegistry


def _bump_formula(monkeypatch, feature_type: str) -> None:
    cls = FeatureRegistry._registry[feature_type]
    monkeypatch.setattr(
        cls, "FORMULA_VERSION", getattr(cls, "FORMULA_VERSION", 1) + 1, raising=False
    )


def test_prepared_signature_follows_formula_version(monkeypatch) -> None:
    config = ExperimentConfig()
    before = _config_cache_signature(config)
    feature_type = create_default_pipeline().feature_configs[0].feature_type

    _bump_formula(monkeypatch, feature_type)

    assert _config_cache_signature(config) != before


def test_prepared_signature_follows_normalizer_changes(monkeypatch) -> None:
    """Issue #1597: a normalizer change must invalidate the prepared cache."""
    import trading_rl.data.cache as cache

    config = ExperimentConfig()
    signature = _config_cache_signature(config)
    # The default pipeline has running-normalised features, all with the guard.
    assert signature["feature_normalization"]
    assert all(
        entry.get("flat_guard") == 3
        for entry in signature["feature_normalization"].values()
    )

    monkeypatch.setattr(cache, "_normalization_signature", lambda fc: {})
    assert "feature_normalization" not in _config_cache_signature(config)


def test_default_pipeline_feature_cache_key_follows_formula_version(
    monkeypatch, tmp_path
) -> None:
    """Issue #1604: without feature_config the key was the constant "default"."""
    from trading_rl.data.cache import _feature_cache_key

    data = tmp_path / "data.parquet"
    data.write_bytes(b"x")
    pipeline = create_default_pipeline()
    before = _feature_cache_key(str(data), None, None)
    # Same key as passing the default pipeline explicitly.
    assert before == _feature_cache_key(str(data), None, pipeline)

    _bump_formula(monkeypatch, pipeline.feature_configs[0].feature_type)

    assert _feature_cache_key(str(data), None, None) != before
