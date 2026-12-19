"""Source checks of scripts/torchrl_trading_example.py, which trains on import."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

_SOURCE = (
    Path(__file__).resolve().parents[1] / "scripts" / "torchrl_trading_example.py"
).read_text()
_TREE = ast.parse(_SOURCE)


def test_features_do_not_depend_on_later_rows():
    """#2022."""
    (func,) = (
        node
        for node in _TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == "lagged_zscore"
    )
    namespace = {"pd": pd}
    exec(ast.unparse(func), namespace)  # noqa: S102 -- our own script, which cannot be imported
    values = pd.Series(np.random.default_rng(0).normal(size=100))
    changed = values.copy()
    changed.iloc[60:] *= 50
    zscore = namespace["lagged_zscore"]
    pd.testing.assert_series_equal(zscore(values)[:60], zscore(changed)[:60])
    assert zscore(values)[10:60].abs().min() > 0
    assert _SOURCE.count("= lagged_zscore(") == 4


def test_downloaded_file_is_the_one_loaded():
    """#2072."""
    assert 'data_path = "data/binance-BTCUSDT-1s.pkl"' in _SOURCE
    assert "df = load_trading_data(data_path)" in _SOURCE


def test_eval_step_count_includes_the_last_step():
    """#2162."""
    assert "eval_rollout['next', 'step_count'].max()" in ast.unparse(_TREE)
