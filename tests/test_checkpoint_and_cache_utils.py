from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trading_rl.cache_utils import (
    clear_all_caches,
    clear_configured_caches,
    get_cache_info,
)
from trading_rl.config import REPO_ROOT, absolute_tracking_uri
from trading_rl.pipeline.checkpoint import (
    _create_resumption_callback,
    _get_episode_count_from_trainer,
    _resolve_experiment_name_from_checkpoint,
    _setup_mlflow_tracking_from_checkpoint,
)
from trading_rl.trainers.checkpointing import CheckpointManager


def _manager(tmp_path, *, interval: int = 10) -> CheckpointManager:
    return CheckpointManager(
        checkpoint_dir=tmp_path / "checkpoints",
        checkpoint_prefix="experiment",
        interval=interval,
    )


def test_checkpoint_manager_does_not_save_before_interval(tmp_path) -> None:
    manager = _manager(tmp_path, interval=10)
    manager.maybe_save(9, lambda path: None)
    assert (
        not list((tmp_path / "checkpoints").glob("*.pt"))
        if (tmp_path / "checkpoints").exists()
        else True
    )


def test_checkpoint_manager_saves_when_interval_reached(tmp_path) -> None:
    manager = _manager(tmp_path, interval=10)
    saved: list[str] = []

    manager.maybe_save(10, saved.append)
    manager.maybe_save(15, saved.append)

    assert len(saved) == 1
    assert saved[0].endswith("experiment_checkpoint_step_10.pt")


def test_only_the_newest_periodic_checkpoint_keeps_its_buffer(tmp_path) -> None:
    manager = _manager(tmp_path, interval=10)
    saved: list[str] = []

    def save(path: str) -> None:
        saved.append(path)
        manager.buffer_dir(path).mkdir(parents=True)

    manager.maybe_save(10, save)
    manager.maybe_save(20, save)

    assert [manager.buffer_dir(path).exists() for path in saved] == [False, True]


def test_interrupt_checkpoint_returns_none_without_checkpoint_config(tmp_path) -> None:
    manager = CheckpointManager(
        checkpoint_dir=None, checkpoint_prefix=None, interval=10
    )
    assert manager.save_interrupt(42, lambda path: None) is None


def test_interrupt_checkpoint_saves_timestamped_file(tmp_path) -> None:
    manager = _manager(tmp_path)
    saved: list[str] = []

    path = manager.save_interrupt(42, saved.append)

    assert path is not None
    assert "experiment_checkpoint_interrupt_step_42_" in path
    assert saved == [path]


def test_get_episode_count_prefers_logged_episode_count() -> None:
    trainer = SimpleNamespace(logs={"episode_log_count": [3, 7]}, total_episodes=99)

    assert _get_episode_count_from_trainer(trainer) == 7


def test_get_episode_count_handles_tensor_like_total() -> None:
    trainer = SimpleNamespace(logs={}, total_episodes=np.array(4))

    assert _get_episode_count_from_trainer(trainer) == 4


def test_setup_mlflow_tracking_from_checkpoint_sets_uri(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        "trading_rl.pipeline.checkpoint.mlflow.set_tracking_uri",
        lambda uri: calls.append(uri),
    )

    uri = _setup_mlflow_tracking_from_checkpoint(
        SimpleNamespace(mlflow_tracking_uri="sqlite:///run.db")
    )

    # A pre-#1947 relative URI is anchored at the repo root, not the cwd.
    expected = f"sqlite:///{(REPO_ROOT / 'run.db').resolve()}"
    assert uri == expected
    assert calls == [expected]


def test_setup_mlflow_tracking_from_checkpoint_ignores_cwd(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(
        "trading_rl.pipeline.checkpoint.mlflow.set_tracking_uri", lambda uri: None
    )
    monkeypatch.chdir(tmp_path)

    uri = _setup_mlflow_tracking_from_checkpoint(
        SimpleNamespace(mlflow_tracking_uri="sqlite:///mlflow.db")
    )

    assert uri == f"sqlite:///{REPO_ROOT / 'mlflow.db'}"


def test_collect_mlflow_meta_stores_absolute_tracking_uri(
    monkeypatch, tmp_path
) -> None:
    import mlflow

    from trading_rl.trainers.base import _collect_mlflow_meta

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "sqlite:///mlflow.db")
    monkeypatch.setattr(mlflow, "active_run", lambda: None)

    meta = _collect_mlflow_meta()

    assert meta["tracking_uri"] == f"sqlite:///{tmp_path.resolve() / 'mlflow.db'}"


@pytest.mark.parametrize(
    "uri",
    [
        "sqlite:////abs/mlflow.db",
        "http://localhost:5000",
        "databricks",
        "file:///abs/mlruns",
    ],
)
def test_absolute_tracking_uri_leaves_non_relative_uris(uri: str) -> None:
    assert absolute_tracking_uri(uri) == uri


def test_resolve_experiment_name_updates_config_and_checkpoint_prefix(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "trading_rl.pipeline.checkpoint.mlflow.get_experiment",
        lambda experiment_id: SimpleNamespace(name="resumed_experiment"),
    )
    config = SimpleNamespace(experiment_name="current")
    trainer = SimpleNamespace(mlflow_experiment_id="12", checkpoint_prefix="current")

    effective = _resolve_experiment_name_from_checkpoint(
        trainer,
        config,
        "current",
        SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert effective == "resumed_experiment"
    assert config.experiment_name == "resumed_experiment"
    assert trainer.checkpoint_prefix == "resumed_experiment"


def test_create_resumption_callback_prefers_configured_price_column(
    monkeypatch,
) -> None:
    captured = {}

    class CallbackProbe:
        def __init__(
            self, experiment_name, *, tracking_uri, price_series, start_run, **reward
        ):
            captured.update(reward)
            captured["experiment_name"] = experiment_name
            captured["tracking_uri"] = tracking_uri
            captured["price_series"] = price_series
            captured["start_run"] = start_run

    monkeypatch.setattr(
        "trading_rl.pipeline.checkpoint.MLflowTrainingCallback", CallbackProbe
    )
    train_df = pd.DataFrame({"mid": [10.0, 11.0], "close": [100.0, 101.0]})
    config = SimpleNamespace(
        env=SimpleNamespace(
            price_column="mid",
            initial_portfolio_value=500.0,
            reward_type="differential_sharpe",
            reward_scale=3.0,
            positions=[-1, 1],
            backend="tradingenv",
            continuous_action_thresholds=[-0.33, 0.33],
        ),
        tracking=SimpleNamespace(tracking_uri="sqlite:///fallback.db"),
    )
    trainer = SimpleNamespace(logs={"episode_log_count": [2]}, total_episodes=0)

    callback = _create_resumption_callback(
        trainer,
        config,
        train_df,
        "exp",
        tracking_uri=None,
    )

    assert isinstance(callback, CallbackProbe)
    assert captured["tracking_uri"] == "sqlite:///fallback.db"
    pd.testing.assert_series_equal(captured["price_series"], train_df["mid"])
    assert callback._episode_count == 2
    assert captured["reward_type"] == "differential_sharpe"
    assert captured["reward_scale"] == 3.0
    assert captured["initial_portfolio_value"] == 500.0
    assert captured["action_positions"] == [-1, 1]


def test_get_cache_info_for_missing_dir(tmp_path) -> None:
    info = get_cache_info(str(tmp_path / "missing"))

    assert info == {"exists": False, "size_mb": 0, "num_files": 0}


def test_get_cache_info_counts_files_and_size(tmp_path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "a.bin").write_bytes(b"1234")
    (cache_dir / "nested").mkdir()
    (cache_dir / "nested" / "b.bin").write_bytes(b"12")

    info = get_cache_info(str(cache_dir))

    assert info["exists"] is True
    assert info["num_files"] == 3
    assert info["size_mb"] == pytest.approx(6 / (1024 * 1024))


def test_clear_all_caches_removes_existing_cache_dir(tmp_path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "x.txt").write_text("cached")

    clear_all_caches(str(cache_dir))

    assert not cache_dir.exists()


def test_clear_all_caches_empties_a_symlinked_cache_dir(tmp_path) -> None:
    # A cache on another disk via a symlink made rmtree raise OSError (#1728).
    target = tmp_path / "external_cache"
    (target / "abc123").mkdir(parents=True)
    (target / "abc123" / "full.parquet").write_text("x")
    (target / "stray.txt").write_text("y")
    link = tmp_path / "feature_transformation"
    link.symlink_to(target, target_is_directory=True)

    clear_all_caches(str(link))

    assert link.is_symlink()
    assert target.is_dir()
    assert list(target.iterdir()) == []


def test_corrected_feature_formula_changes_the_cache_key_unless_pinned():
    """Issue #903: features cached under the old formula are not reused."""
    from trading_rl.data.cache import _formula_signature
    from trading_rl.features.base import FeatureConfig

    fixed = FeatureConfig(name="q", feature_type="queue_depletion", params={})
    pinned = FeatureConfig(
        name="q", feature_type="queue_depletion", params={"legacy_formula": True}
    )
    plain = FeatureConfig(name="r", feature_type="log_return", params={})
    from trading_rl.features.lob_flow_features import QueueDepletionFeature

    version = QueueDepletionFeature.FORMULA_VERSION
    assert version >= 2
    assert _formula_signature(fixed) == {"formula_version": version}
    assert _formula_signature(pinned) == {}
    # Session-local bar features carry their own key; the pin drops it (#1493).
    assert _formula_signature(plain) == {"session_formula": 1}
    pinned_plain = FeatureConfig(
        name="r", feature_type="log_return", params={"legacy_session_formula": True}
    )
    assert _formula_signature(pinned_plain) == {}


def test_checkpoint_load_fills_defaults_for_missing_keys(tmp_path):
    """Issue #945: missing counters must load as 0/{}, not None."""
    import torch

    from trading_rl.trainers.checkpointing import CheckpointManager

    path = tmp_path / "old.pt"
    torch.save(
        {"algorithm": "td3", "actor_params_state": {}, "value_params_state": {}}, path
    )
    ckpt = CheckpointManager(None, None, 0).load(str(path))
    assert ckpt.total_count == 0
    assert ckpt.total_episodes == 0
    assert ckpt.logs == {}
    assert ckpt.episode_log_count == 0


def test_checkpoint_round_trips_the_training_seed(tmp_path):
    """Issue #1845: evaluate/resume need the seed the run was trained with."""
    from trading_rl.trainers.checkpointing import TrainingCheckpoint

    path = tmp_path / "seeded.pt"
    manager = CheckpointManager(None, None, 0)
    manager.save(
        str(path),
        TrainingCheckpoint(
            algorithm="td3",
            total_count=1,
            total_episodes=0,
            logs={},
            network_state={"actor_params_state": {}, "value_params_state": {}},
            seed=7,
        ),
    )
    assert manager.load(str(path)).seed == 7


def test_runtime_hooks_count_cadence_from_the_resumed_step():
    """Issue #938: hooks must not fire on the first batch after a resume."""
    from types import SimpleNamespace

    from trading_rl.trainers.runtime_hooks import (
        PeriodicEvaluationHook,
        PeriodicExplainabilityHook,
        TrainerRuntimeHooks,
    )

    hooks = TrainerRuntimeHooks(
        SimpleNamespace(config=SimpleNamespace(), total_count=0)
    )
    hooks._evaluation = PeriodicEvaluationHook(splits=[], config=None, algorithm="td3")
    hooks._explainability = PeriodicExplainabilityHook(
        df=None, max_steps=1, config=None
    )
    hooks.resume_at(1_000_000)
    assert hooks._evaluation.last_step == 1_000_000
    assert hooks._explainability.last_step == 1_000_000


def test_runtime_hooks_resume_from_checkpointed_fire_steps():
    """#1397: a final/interrupt checkpoint step is not the last fire step."""
    from types import SimpleNamespace

    from trading_rl.trainers.runtime_hooks import (
        PeriodicEvaluationHook,
        TrainerRuntimeHooks,
    )

    hooks = TrainerRuntimeHooks(
        SimpleNamespace(config=SimpleNamespace(), total_count=0)
    )
    cfg = SimpleNamespace(
        training=SimpleNamespace(
            temp_eval=SimpleNamespace(interval=400, dense_enabled=True)
        )
    )
    hooks._evaluation = PeriodicEvaluationHook(
        splits=[], config=cfg, algorithm="td3", effective_interval=400
    )
    hooks.resume_at(600, {"evaluation": 400, "effective_interval": 200})
    assert hooks._evaluation.last_step == 400
    assert hooks._evaluation.effective_interval == 200
    assert hooks.schedule_state() == {
        "evaluation": 400,
        "effective_interval": 200,
        "base_interval": 400,
    }


def test_runtime_hooks_resume_uses_configured_interval_when_it_changed():
    """#1450: a changed base interval or disabled dense eval wins over the save."""
    from types import SimpleNamespace

    from trading_rl.trainers.runtime_hooks import (
        PeriodicEvaluationHook,
        TrainerRuntimeHooks,
    )

    def resumed_interval(interval: int, dense: bool) -> int:
        cfg = SimpleNamespace(
            training=SimpleNamespace(
                temp_eval=SimpleNamespace(interval=interval, dense_enabled=dense)
            )
        )
        hooks = TrainerRuntimeHooks(
            SimpleNamespace(config=SimpleNamespace(), total_count=0)
        )
        hooks._evaluation = PeriodicEvaluationHook(
            splits=[], config=cfg, algorithm="td3", effective_interval=interval
        )
        hooks.resume_at(
            600,
            {"evaluation": 500, "effective_interval": 100, "base_interval": 1000},
        )
        return hooks._evaluation.effective_interval

    assert resumed_interval(50, dense=True) == 50
    assert resumed_interval(1000, dense=False) == 1000
    assert resumed_interval(1000, dense=True) == 100


def test_checkpoint_manager_records_its_own_fire_in_the_snapshot(tmp_path):
    from trading_rl.trainers.checkpointing import CheckpointManager

    manager = CheckpointManager(tmp_path, "run", interval=100)
    seen: list[int] = []
    manager.maybe_save(100, lambda _p: seen.append(manager._last_checkpoint_step))
    assert seen == [100]


def test_resumed_run_draws_a_different_random_stream():
    """Issue #910: resuming at step N must not replay the stream from step 0."""
    from types import SimpleNamespace

    import torch

    from trading_rl.pipeline.checkpoint import _reseed_for_resume, _resume_seed
    from trading_rl.pipeline.training import set_seed

    log = SimpleNamespace(info=lambda *a, **k: None)
    set_seed(42)
    fresh = torch.rand(3)
    _reseed_for_resume(SimpleNamespace(seed=42), 1_000_000, log)
    resumed = torch.rand(3)
    assert not torch.equal(fresh, resumed)
    assert _resume_seed(42, 1_000_000) == _resume_seed(42, 1_000_000)


def test_resume_reseeds_env_private_rng_through_wrappers():
    """#1144: the streaming env's own Generator must leave the original stream."""
    from types import SimpleNamespace

    import numpy as np

    from trading_rl.pipeline.checkpoint import _reseed_for_resume, _resume_seed

    inner = SimpleNamespace(_symbol_rng=np.random.default_rng(42), _symbol_queue=[1, 2])
    wrapper = SimpleNamespace(base_env=SimpleNamespace(_env=inner))
    fresh = np.random.default_rng(42).integers(0, 10**9)
    log = SimpleNamespace(info=lambda *a, **k: None)
    _reseed_for_resume(SimpleNamespace(seed=42), 500, log, env=wrapper)
    expected = np.random.default_rng(_resume_seed(42, 500)).integers(0, 10**9)
    assert inner._symbol_rng.integers(0, 10**9) == expected != fresh
    assert inner._symbol_queue == []


def test_resume_resets_collector_after_env_reseed():
    """#1572: the episode the collector drew at build time must be redrawn."""
    from types import SimpleNamespace

    import numpy as np

    from trading_rl.pipeline.checkpoint import _reseed_for_resume, _resume_seed

    inner = SimpleNamespace(_symbol_rng=np.random.default_rng(42), _symbol_queue=[])
    draws: list[int] = []
    collector = SimpleNamespace(
        reset=lambda: draws.append(int(inner._symbol_rng.integers(0, 10**9)))
    )
    log = SimpleNamespace(info=lambda *a, **k: None)
    _reseed_for_resume(
        SimpleNamespace(seed=42), 500, log, env=inner, collector=collector
    )
    expected = np.random.default_rng(_resume_seed(42, 500)).integers(0, 10**9)
    assert draws == [expected]


def test_resume_does_not_reset_collector_without_env_reseed():
    from types import SimpleNamespace

    from trading_rl.pipeline.checkpoint import _reseed_for_resume

    calls: list[int] = []
    collector = SimpleNamespace(reset=lambda: calls.append(1))
    log = SimpleNamespace(info=lambda *a, **k: None)
    _reseed_for_resume(
        SimpleNamespace(seed=42), 500, log, env=SimpleNamespace(), collector=collector
    )
    assert calls == []


def test_clear_configured_caches_targets_scenario_cache_dir(tmp_path) -> None:
    # --clear-cache used to clear only the default dir and leave a scenario's
    # own feature_cache_dir for the next run to reuse (#1017).
    from types import SimpleNamespace

    cache_dir = tmp_path / "feature_transformation_1s"
    cache_dir.mkdir()
    (cache_dir / "entry.parquet").write_bytes(b"x")
    config = SimpleNamespace(data=SimpleNamespace(feature_cache_dir=str(cache_dir)))

    assert clear_configured_caches(config) == [str(cache_dir)]
    assert not cache_dir.exists()


def test_clear_configured_caches_noop_when_cache_disabled() -> None:
    from types import SimpleNamespace

    config = SimpleNamespace(data=SimpleNamespace(feature_cache_dir=None))
    assert clear_configured_caches(config) == []


def test_clear_configured_caches_invalidates_prepared_cache(tmp_path) -> None:
    # A lazy_load prepared-splits hit bypasses the feature cache (#1334).
    from types import SimpleNamespace

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    for name in (
        "_prepared_cache_metadata.json",
        "train_prepared.parquet",
        "val_AAPL_prepared.parquet",
        "pipeline_state.pkl",
        "notes.txt",
    ):
        (prepared / name).write_bytes(b"x")
    config = SimpleNamespace(
        data=SimpleNamespace(
            feature_cache_dir=None, lazy_load=True, prepared_data_dir=str(prepared)
        )
    )

    assert clear_configured_caches(config) == [str(prepared)]
    assert [p.name for p in prepared.iterdir()] == ["notes.txt"]


def test_resumption_callback_is_seeded_with_earlier_episodes(monkeypatch) -> None:
    """#1395: whole-run summaries must include the pre-resume segment."""

    class CallbackProbe:
        def __init__(self, *args, **kwargs):
            self.training_stats = {"episode_rewards": [], "position_change_counts": []}
            self.position_change_counts = []
            self.prior_action_count = 0

    monkeypatch.setattr(
        "trading_rl.pipeline.checkpoint.MLflowTrainingCallback", CallbackProbe
    )
    config = SimpleNamespace(
        env=SimpleNamespace(
            price_column="close",
            initial_portfolio_value=500.0,
            reward_type="log_return",
            reward_scale=1.0,
            positions=[-1, 1],
            backend="tradingenv",
            continuous_action_thresholds=[-0.33, 0.33],
        ),
        tracking=SimpleNamespace(tracking_uri=None),
    )
    trainer = SimpleNamespace(
        logs={
            "episode_log_count": [2],
            "cb_episode_reward": [-0.1, 0.2],
            "cb_position_changes": [3, 4],
            "cb_n_actions": [10, 12],
        },
        total_episodes=2,
    )
    callback = _create_resumption_callback(
        trainer, config, pd.DataFrame({"close": [1.0, 2.0]}), "exp", tracking_uri=None
    )
    assert callback.training_stats["episode_rewards"] == [-0.1, 0.2]
    assert callback.training_stats["position_change_counts"] == [3, 4]
    assert callback.position_change_counts == [3, 4]
    assert callback.prior_action_count == 22


def test_checkpoint_progress_ignores_step_in_run_name(tmp_path) -> None:
    from trading_rl.trainers.checkpointing import checkpoint_progress

    resumed = tmp_path / "resumed_step_5000_checkpoint_step_8000.pt"
    periodic = tmp_path / "hunt_checkpoint_step_6000.pt"
    interrupt = tmp_path / "hunt_checkpoint_interrupt_step_7000_20260101.pt"
    for p in (resumed, periodic, interrupt):
        p.touch()

    assert checkpoint_progress(resumed)[0] == 8000
    assert checkpoint_progress(periodic)[0] == 6000
    assert checkpoint_progress(interrupt)[0] == 7000


def test_dense_eval_history_survives_resume(tmp_path):
    """#1451: the dense-eval trend continues from the checkpoint."""
    from types import SimpleNamespace

    import torch

    from trading_rl.trainers.runtime_hooks import (
        PeriodicEvaluationHook,
        TrainerRuntimeHooks,
    )

    cfg = SimpleNamespace(
        training=SimpleNamespace(
            temp_eval=SimpleNamespace(interval=100, dense_enabled=True)
        )
    )

    def make() -> TrainerRuntimeHooks:
        hooks = TrainerRuntimeHooks(
            SimpleNamespace(config=SimpleNamespace(), total_count=0)
        )
        hooks._evaluation = PeriodicEvaluationHook(
            splits=[], config=cfg, algorithm="td3", effective_interval=100
        )
        return hooks

    first = make()
    first._evaluation.dense_reward_history = {"val": [(100, 0.1), (200, 0.2)]}
    path = tmp_path / "state.pt"
    torch.save(first.schedule_state(), path)
    saved = torch.load(path, weights_only=True)

    second = make()
    second.resume_at(200, saved)
    assert second._evaluation.dense_reward_history == {"val": [(100, 0.1), (200, 0.2)]}


def test_normalized_features_carry_flat_guard_cache_entry():
    """Running/rolling normalised features key on the #1394 flat guard (#1495)."""
    from trading_rl.data.cache import _normalization_signature
    from trading_rl.features.base import FeatureConfig

    running = FeatureConfig(
        name="a",
        feature_type="log_return",
        normalize=True,
        normalization_method="running",
        normalization_min_periods=1,
    )
    plain = FeatureConfig(name="b", feature_type="log_return", normalize=False)
    assert _normalization_signature(running)["flat_guard"] == 3
    assert _normalization_signature(plain) == {}


def test_progression_history_survives_resume(tmp_path):
    """#1451: the equity-progression plot history continues after a resume."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    from trading_rl.evaluation.returns import ReturnKind, ReturnSeries
    from trading_rl.trainers import runtime_hooks
    from trading_rl.trainers.runtime_hooks import TrainerRuntimeHooks

    def make() -> TrainerRuntimeHooks:
        return TrainerRuntimeHooks(
            SimpleNamespace(config=SimpleNamespace(), total_count=0)
        )

    cap = runtime_hooks._MAX_PROGRESSION_CHECKPOINTS
    first = make()
    first._progression_history = {
        "train": [
            (100 * (i + 1), ReturnSeries(np.array([0.01 * i, -0.02, 0.5]), "simple"))
            for i in range(cap + 3)
        ],
        "val": [
            (
                100,
                ReturnSeries(
                    np.array([1.0, 1.1, 1.05]),
                    ReturnKind.EQUITY,
                    name="val_eq",
                    includes_initial=True,
                ),
            )
        ],
    }
    path = tmp_path / "state.pt"
    torch.save({"schedule_state": first.schedule_state()}, path)
    saved = torch.load(path, weights_only=True)["schedule_state"]

    second = make()
    second.resume_at(200, saved)
    restored = second._progression_history
    expected_train = first._progression_history["train"][-cap:]
    assert [s for s, _ in restored["train"]] == [s for s, _ in expected_train]
    for (_, got), (_, want) in zip(restored["train"], expected_train, strict=True):
        assert got.kind == ReturnKind.SIMPLE
        np.testing.assert_array_equal(got.values, want.values)
    (step, val_rs) = restored["val"][0]
    assert step == 100
    assert val_rs.kind == ReturnKind.EQUITY
    assert val_rs.name == "val_eq"
    assert val_rs.includes_initial is True
    np.testing.assert_array_equal(val_rs.values, [1.0, 1.1, 1.05])


def test_progression_history_absent_in_old_checkpoint():
    """#1451: checkpoints saved before the field existed start empty."""
    from types import SimpleNamespace

    from trading_rl.trainers.runtime_hooks import TrainerRuntimeHooks

    hooks = TrainerRuntimeHooks(
        SimpleNamespace(config=SimpleNamespace(), total_count=0)
    )
    hooks.resume_at(500, {"evaluation": 400})
    assert hooks._progression_history == {}


def _hooks_with_split_enum_history():
    """Hooks whose eval history is keyed by SplitName, as temp eval writes it."""
    from types import SimpleNamespace

    import numpy as np

    from trading_rl.constants import SplitName
    from trading_rl.evaluation.returns import ReturnSeries
    from trading_rl.trainers.runtime_hooks import (
        PeriodicEvaluationHook,
        TrainerRuntimeHooks,
    )

    cfg = SimpleNamespace(
        training=SimpleNamespace(
            temp_eval=SimpleNamespace(interval=100, dense_enabled=True)
        )
    )
    hooks = TrainerRuntimeHooks(
        SimpleNamespace(config=SimpleNamespace(), total_count=0)
    )
    hooks._evaluation = PeriodicEvaluationHook(
        splits=[], config=cfg, algorithm="td3", effective_interval=100
    )
    hooks._evaluation.dense_reward_history = {SplitName.VAL: [(100, 0.1)]}
    hooks._progression_history = {
        SplitName.VAL: [(100, ReturnSeries(np.array([0.01, -0.02]), "simple"))]
    }
    return hooks


def test_schedule_state_with_split_enum_keys_uses_plain_str_keys(tmp_path):
    """#1816: SplitName keys must not reach the checkpoint (weights_only=True)."""
    import torch

    hooks = _hooks_with_split_enum_history()
    state = hooks.schedule_state()
    for name in ("dense_history", "progression_history"):
        assert [type(k) for k in state[name]] == [str]

    path = tmp_path / "state.pt"
    torch.save({"schedule_state": state}, path)
    saved = torch.load(path, weights_only=True)["schedule_state"]
    resumed = _hooks_with_split_enum_history()
    resumed.resume_at(100, saved)
    assert list(resumed._progression_history) == ["val"]
    assert resumed._evaluation.dense_reward_history == {"val": [(100, 0.1)]}


def test_checkpoint_with_legacy_split_enum_keys_still_loads(tmp_path):
    """#1816: checkpoints written with SplitName keys load with weights_only=True."""
    import torch

    import trading_rl  # noqa: F401  # registers SplitName as a safe global
    from trading_rl.constants import SplitName

    hooks = _hooks_with_split_enum_history()
    state = hooks.schedule_state()
    legacy = {
        "dense_history": {SplitName.VAL: state["dense_history"]["val"]},
        "progression_history": {SplitName.VAL: state["progression_history"]["val"]},
    }
    path = tmp_path / "legacy.pt"
    torch.save({"schedule_state": legacy}, path)
    saved = torch.load(path, weights_only=True)["schedule_state"]

    resumed = _hooks_with_split_enum_history()
    resumed.resume_at(100, saved)
    assert [type(k) for k in resumed._progression_history] == [str]
    assert resumed._evaluation.dense_reward_history == {"val": [(100, 0.1)]}


def test_rolling_normalized_features_key_on_constant_window_guard():
    """#1875: the #1833 constant-window fix changed rolling z-scores, so caches
    keyed before it must miss; running features keep their key."""
    from trading_rl.data.cache import _normalization_signature
    from trading_rl.features.base import FeatureConfig

    rolling = FeatureConfig(
        name="a",
        feature_type="log_return",
        normalize=True,
        normalization_method="rolling",
        normalization_min_periods=10,
    )
    running = FeatureConfig(
        name="b",
        feature_type="log_return",
        normalize=True,
        normalization_method="running",
        normalization_min_periods=1,
    )
    assert _normalization_signature(rolling)["rolling_constant_guard"] == 1
    assert "rolling_constant_guard" not in _normalization_signature(running)
