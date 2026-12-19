"""Source checks of scripts/torchrl_trading_example.py, which trains on import."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

_SOURCE = (
    Path(__file__).resolve().parents[1] / "scripts" / "torchrl_trading_example.py"
).read_text()
_TREE = ast.parse(_SOURCE)


def _call(name: str) -> dict[str, str]:
    """Keyword arguments of the single call to ``name``, as source text."""
    (call,) = (
        node
        for node in ast.walk(_TREE)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == name
    )
    return {kw.arg: ast.unparse(kw.value) for kw in call.keywords}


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


def test_critic_is_trained_on_executed_actions():
    """#2023: the critic must not take the policy's probabilities as the action."""
    critic = _call("ValueOperator")
    assert critic["in_keys"] == "['observation']"
    assert critic["out_keys"] == "['action_value']"
    assert _call("DiscreteSACLoss")["qvalue_network"] == "value_net"


def test_downloaded_file_is_the_one_loaded():
    """#2072."""
    assert 'data_path = "data/binance-BTCUSDT-1s.pkl"' in _SOURCE
    assert "df = load_trading_data(data_path)" in _SOURCE


def test_collector_warms_up_with_random_actions():
    """#2103."""
    assert _call("Collector")["init_random_frames"] == "init_rand_steps"


def test_eval_step_count_includes_the_last_step():
    """#2162."""
    assert "eval_rollout['next', 'step_count'].max()" in ast.unparse(_TREE)
