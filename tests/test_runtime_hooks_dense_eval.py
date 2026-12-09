"""Issues #907, #933, #939: periodic evaluation cadence and failure counting."""

from types import SimpleNamespace

from trading_rl.trainers.runtime_hooks import (
    PeriodicEvaluationHook,
    TrainerRuntimeHooks,
)


def _hooks():
    hooks = TrainerRuntimeHooks(
        SimpleNamespace(config=SimpleNamespace(), total_count=0)
    )
    temp_eval = SimpleNamespace(
        dense_enabled=True,
        dense_window=2,
        dense_improvement_threshold=0.1,
        dense_min_evals=3,
        interval=1000,
        dense_interval=None,
    )
    hook = PeriodicEvaluationHook(
        splits=[],
        config=SimpleNamespace(training=SimpleNamespace(temp_eval=temp_eval)),
        algorithm="td3",
        effective_interval=1000,
    )
    return hooks, hook


def test_improving_split_keeps_dense_mode_whatever_the_order():
    hooks, hook = _hooks()
    for i in range(6):
        votes = [
            hooks._update_eval_density(hook, "train", 0.01 * 2**i, i),
            hooks._update_eval_density(hook, "val", 0.01, i),
        ]
        hooks._apply_eval_density(hook, votes)
        if i >= 3:
            assert hook.effective_interval == 500, i


def test_noise_from_a_zero_baseline_does_not_trigger_dense_mode():
    hooks, hook = _hooks()
    for i, value in enumerate([0.0, 0.0, 1e-7, 1e-7]):
        hooks._apply_eval_density(
            hook, [hooks._update_eval_density(hook, "val", value, i)]
        )
    assert hook.effective_interval == 1000


def test_eval_failures_are_counted_per_split():
    hooks, _ = _hooks()
    assert hooks._eval_consecutive_failures == {}


def test_explainability_failure_log_includes_the_traceback():
    from loguru import logger as loguru_logger

    hooks, _ = _hooks()
    messages: list[str] = []
    sink_id = loguru_logger.add(lambda m: messages.append(str(m)), level="ERROR")
    try:
        # The hook lacks every attribute the run needs, so the body raises.
        hooks._run_temporary_explainability(5, SimpleNamespace())
    finally:
        loguru_logger.remove(sink_id)

    joined = "".join(messages)
    assert "Temporary explainability failed" in joined
    assert "Traceback" in joined
    assert "AttributeError" in joined
