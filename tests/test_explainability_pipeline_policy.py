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
