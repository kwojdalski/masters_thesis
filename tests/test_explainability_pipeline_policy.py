"""Issue #899: the explainability rollout must use the trained actor."""

from types import SimpleNamespace

import torch

from trading_rl.pipeline.explainability import run_explainability_analysis


class _Env:
    def __init__(self):
        self.calls = []

    def rollout(self, **kwargs):
        self.calls.append(kwargs)
        return {"observation": torch.zeros(3, 2)}


def test_rollout_uses_trained_actor():
    env = _Env()
    actor = object()
    config = SimpleNamespace(
        explainability=SimpleNamespace(enabled=True, n_steps=3, methods=[]),
        env=SimpleNamespace(feature_columns=["feature_a", "feature_b"]),
    )
    run_explainability_analysis(
        config=config,
        trainer=SimpleNamespace(actor=actor),
        eval_ctx=SimpleNamespace(env=env, max_steps=99),
        train_df=None,
        logger=SimpleNamespace(info=print, debug=print, warning=print, exception=print),
    )
    assert env.calls and env.calls[0]["policy"] is actor
    assert env.calls[0]["max_steps"] == 3


def test_position_feature_name_is_appended(monkeypatch):
    """#1263: include_position_feature adds a feature_position column last."""
    import trading_rl.pipeline.explainability as mod

    seen = {}

    class _Env3(_Env):
        def rollout(self, **kwargs):
            return {"observation": torch.zeros(3, 3)}

    class _Analyzer:
        def __init__(self, trainer, feature_names):
            seen["names"] = feature_names

    monkeypatch.setattr(mod, "RLInterpretabilityAnalyzer", _Analyzer)
    config = SimpleNamespace(
        explainability=SimpleNamespace(enabled=True, n_steps=3, methods=[]),
        env=SimpleNamespace(
            feature_columns=["feature_a", "feature_b"],
            include_position_feature=True,
        ),
    )
    run_explainability_analysis(
        config=config,
        trainer=SimpleNamespace(actor=object()),
        eval_ctx=SimpleNamespace(env=_Env3(), max_steps=99),
        train_df=None,
        logger=SimpleNamespace(
            info=print, debug=print, warning=print, exception=print, error=print
        ),
    )
    assert seen["names"] == ["feature_a", "feature_b", "feature_position"]


def test_gym_trading_env_dynamic_feature_names_are_appended(monkeypatch):
    """#1487: gym_trading_env adds last/real position columns to the observation."""
    import trading_rl.pipeline.explainability as mod

    seen = {}

    class _Env4(_Env):
        def rollout(self, **kwargs):
            return {"observation": torch.zeros(3, 4)}

    class _Analyzer:
        def __init__(self, trainer, feature_names):
            seen["names"] = feature_names

    monkeypatch.setattr(mod, "RLInterpretabilityAnalyzer", _Analyzer)
    config = SimpleNamespace(
        explainability=SimpleNamespace(enabled=True, n_steps=3, methods=[]),
        env=SimpleNamespace(
            feature_columns=["feature_a", "feature_b"],
            backend="gym_trading_env.continuous",
        ),
    )
    run_explainability_analysis(
        config=config,
        trainer=SimpleNamespace(actor=object()),
        eval_ctx=SimpleNamespace(env=_Env4(), max_steps=99),
        train_df=None,
        logger=SimpleNamespace(
            info=print, debug=print, warning=print, exception=print, error=print
        ),
    )
    assert seen["names"] == [
        "feature_a",
        "feature_b",
        "dynamic_feature_last_position_taken",
        "dynamic_feature_real_position",
    ]


def test_listed_position_feature_is_moved_last(monkeypatch):
    """#1489: names follow the observation layout, position feature last."""
    import trading_rl.pipeline.explainability as mod

    seen = {}

    class _Env3(_Env):
        def rollout(self, **kwargs):
            return {"observation": torch.zeros(3, 3)}

    class _Analyzer:
        def __init__(self, trainer, feature_names):
            seen["names"] = feature_names

    monkeypatch.setattr(mod, "RLInterpretabilityAnalyzer", _Analyzer)
    config = SimpleNamespace(
        explainability=SimpleNamespace(enabled=True, n_steps=3, methods=[]),
        env=SimpleNamespace(
            feature_columns=["feature_position", "feature_a", "feature_b"],
            include_position_feature=True,
        ),
    )
    run_explainability_analysis(
        config=config,
        trainer=SimpleNamespace(actor=object()),
        eval_ctx=SimpleNamespace(env=_Env3(), max_steps=99),
        train_df=None,
        logger=SimpleNamespace(
            info=print, debug=print, warning=print, exception=print, error=print
        ),
    )
    assert seen["names"] == ["feature_a", "feature_b", "feature_position"]


def test_failure_propagates_to_caller():
    """#1279: a failing analysis must raise so hooks can count it."""
    import pytest

    class _Boom(_Env):
        def rollout(self, **kwargs):
            raise RuntimeError("boom")

    config = SimpleNamespace(
        explainability=SimpleNamespace(enabled=True, n_steps=3, methods=[]),
        env=SimpleNamespace(feature_columns=["a"]),
    )
    with pytest.raises(RuntimeError, match="boom"):
        run_explainability_analysis(
            config=config,
            trainer=SimpleNamespace(actor=object()),
            eval_ctx=SimpleNamespace(env=_Boom(), max_steps=9),
            train_df=None,
            logger=SimpleNamespace(info=print, debug=print, warning=print, error=print),
        )


def test_gym_trading_env_names_follow_dataframe_order(monkeypatch):
    """#1571: gym_trading_env observes features in frame order, not config order."""
    import pandas as pd

    import trading_rl.pipeline.explainability as mod

    seen = {}

    class _Env4(_Env):
        def rollout(self, **kwargs):
            return {"observation": torch.zeros(3, 4)}

    class _Analyzer:
        def __init__(self, trainer, feature_names):
            seen["names"] = feature_names

    monkeypatch.setattr(mod, "RLInterpretabilityAnalyzer", _Analyzer)
    config = SimpleNamespace(
        explainability=SimpleNamespace(enabled=True, n_steps=3, methods=[]),
        env=SimpleNamespace(
            feature_columns=["feature_b", "feature_a"],
            backend="gym_trading_env.discrete",
        ),
    )
    train_df = pd.DataFrame({"close": [1.0], "feature_a": [1.0], "feature_b": [2.0]})
    run_explainability_analysis(
        config=config,
        trainer=SimpleNamespace(actor=object()),
        eval_ctx=SimpleNamespace(env=_Env4(), max_steps=99),
        train_df=train_df,
        logger=SimpleNamespace(
            info=print, debug=print, warning=print, exception=print, error=print
        ),
    )
    assert seen["names"] == [
        "feature_a",
        "feature_b",
        "dynamic_feature_last_position_taken",
        "dynamic_feature_real_position",
    ]


def test_empty_feature_columns_is_explicit_empty_selection(monkeypatch):
    """#1574: feature_columns=[] observes only the runtime position."""
    import pandas as pd

    import trading_rl.pipeline.explainability as mod

    seen = {}

    class _Env1(_Env):
        def rollout(self, **kwargs):
            return {"observation": torch.zeros(3, 1)}

    class _Analyzer:
        def __init__(self, trainer, feature_names):
            seen["names"] = feature_names

    monkeypatch.setattr(mod, "RLInterpretabilityAnalyzer", _Analyzer)
    config = SimpleNamespace(
        explainability=SimpleNamespace(enabled=True, n_steps=3, methods=[]),
        env=SimpleNamespace(
            feature_columns=[],
            include_position_feature=True,
            backend="tradingenv",
        ),
    )
    train_df = pd.DataFrame({"close": [1.0], "feature_a": [1.0], "feature_b": [2.0]})
    run_explainability_analysis(
        config=config,
        trainer=SimpleNamespace(actor=object()),
        eval_ctx=SimpleNamespace(env=_Env1(), max_steps=99),
        train_df=train_df,
        logger=SimpleNamespace(
            info=print, debug=print, warning=print, exception=print, error=print
        ),
    )
    assert seen["names"] == ["feature_position"]


def test_empty_feature_columns_means_all_on_gym_trading_env(monkeypatch):
    """#1723: gym_trading_env builders observe every feature column for []."""
    import pandas as pd

    import trading_rl.pipeline.explainability as mod

    seen = {}

    class _Env4(_Env):
        def rollout(self, **kwargs):
            return {"observation": torch.zeros(3, 4)}

    class _Analyzer:
        def __init__(self, trainer, feature_names):
            seen["names"] = feature_names

    monkeypatch.setattr(mod, "RLInterpretabilityAnalyzer", _Analyzer)
    config = SimpleNamespace(
        explainability=SimpleNamespace(enabled=True, n_steps=3, methods=[]),
        env=SimpleNamespace(
            feature_columns=[],
            include_position_feature=False,
            backend="gym_trading_env.discrete",
        ),
    )
    train_df = pd.DataFrame({"close": [1.0], "feature_a": [1.0], "feature_b": [2.0]})
    run_explainability_analysis(
        config=config,
        trainer=SimpleNamespace(actor=object()),
        eval_ctx=SimpleNamespace(env=_Env4(), max_steps=99),
        train_df=train_df,
        logger=SimpleNamespace(
            info=print, debug=print, warning=print, exception=print, error=print
        ),
    )
    assert seen["names"] == [
        "feature_a",
        "feature_b",
        "dynamic_feature_last_position_taken",
        "dynamic_feature_real_position",
    ]


def _anytrading_names(monkeypatch, *, use_features: bool, feature_columns):
    import pandas as pd

    import trading_rl.pipeline.explainability as mod

    seen = {}

    class _Analyzer:
        def __init__(self, trainer, feature_names):
            seen["names"] = feature_names

    monkeypatch.setattr(mod, "RLInterpretabilityAnalyzer", _Analyzer)
    config = SimpleNamespace(
        explainability=SimpleNamespace(enabled=True, n_steps=3, methods=[]),
        env=SimpleNamespace(
            feature_columns=feature_columns,
            include_position_feature=False,
            backend="gym_anytrading.stocks",
            anytrading_use_features=use_features,
        ),
    )
    train_df = pd.DataFrame({"close": [1.0], "feature_a": [1.0], "feature_b": [2.0]})
    run_explainability_analysis(
        config=config,
        trainer=SimpleNamespace(actor=object()),
        eval_ctx=SimpleNamespace(env=_Env(), max_steps=99),
        train_df=train_df,
        logger=SimpleNamespace(
            info=print, debug=print, warning=print, exception=print, error=print
        ),
    )
    return seen["names"]


def test_anytrading_raw_window_is_named_close_and_diff(monkeypatch):
    """#1731: without features gym_anytrading observes (Close, diff(Close))."""
    names = _anytrading_names(
        monkeypatch,
        use_features=False,
        feature_columns=["feature_a", "feature_b"],
    )
    assert names == ["Close", "Close_diff"]


def test_anytrading_with_features_keeps_feature_names(monkeypatch):
    names = _anytrading_names(monkeypatch, use_features=True, feature_columns=[])
    assert names == ["feature_a", "feature_b"]
