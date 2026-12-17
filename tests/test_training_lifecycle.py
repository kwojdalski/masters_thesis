"""Train, checkpoint, resume and interrupt a small but real experiment."""

from __future__ import annotations

import threading
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch

from trading_rl import train_trading_agent as agent
from trading_rl.config import ExperimentConfig

_FEATURES = """
features:
  - name: lag1
    feature_type: return_lag
    normalize: true
    params: {column: close, lag: 1}
  - name: trend
    feature_type: trend
    normalize: false
"""


@pytest.fixture
def make_config(tmp_path: Path):
    rng = np.random.default_rng(42)
    index = pd.date_range("2024-01-01", periods=400, freq="h")
    close = pd.Series(100 + rng.normal(0, 0.4, 400).cumsum(), index=index)
    data = pd.DataFrame(
        dict.fromkeys(("open", "high", "low", "close"), close) | {"volume": 1000.0}
    )
    data.to_parquet(tmp_path / "data.parquet")
    (tmp_path / "features.yaml").write_text(_FEATURES)

    def _make(algorithm: str = "TD3", **training) -> ExperimentConfig:
        return ExperimentConfig.from_dict(
            {
                "experiment_name": "lifecycle",
                "seed": 3,
                "data": {
                    "data_path": str(tmp_path / "data.parquet"),
                    "train_size": 200,
                    "validation_size": 100,
                    "download_data": False,
                    "feature_config": str(tmp_path / "features.yaml"),
                    "warmup_rows": 0,
                    "feature_cache_dir": None,
                },
                "env": {
                    "backend": "tradingenv",
                    "price_column": "close",
                    "feature_columns": ["feature_lag1", "feature_trend"],
                    "reward_type": "differential_sharpe",
                },
                "training": {
                    "algorithm": algorithm,
                    "max_steps": 600,
                    "frames_per_batch": 100,
                    "sample_size": 32,
                    "init_rand_steps": 200,
                    "optim_steps_per_batch": 1,
                    "log_interval": 100_000,
                    "eval_interval": 0,
                    "buffer_size": 1_000,
                    "skip_guardrails": True,
                    "skip_guardrail_prompts": True,
                    "ipc_enabled": False,
                    **training,
                },
                "evaluation": {"eval_steps": 20, "skip_final_eval": True},
                "logging": {
                    "log_dir": str(tmp_path / "runs"),
                    "log_level": "WARNING",
                    "save_plots": False,
                },
                "tracking": {"tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}"},
            }
        )

    yield _make
    while mlflow.active_run():
        mlflow.end_run()


def _checkpoint(root: Path, pattern: str) -> tuple[Path, dict]:
    (path,) = root.rglob(pattern)
    return path, torch.load(path, weights_only=True)


def test_periodic_checkpoint_is_complete_and_resumes_past_max_steps(
    make_config, tmp_path: Path
) -> None:
    options = {"checkpoint_interval": 300, "save_buffer": True}
    agent.run_single_experiment(make_config(**options))
    mlflow.end_run()

    path, saved = _checkpoint(tmp_path, "*_step_600.pt")
    assert saved["feature_pipeline_state"]
    assert Path(saved["replay_buffer_path"]).exists()

    result = agent.run_single_experiment(
        make_config(**options), checkpoint_path=str(path), additional_steps=1_000
    )

    trainer = result["trainer"]
    assert trainer.total_count == 1_600  # more than config.max_steps on top
    assert len(trainer.replay_buffer) == 1_000  # capacity; started from 600
    assert trainer.logs["episode_log_count"][-1] == trainer.callback._episode_count
    values = trainer.callback.training_stats["portfolio_valuations"]
    assert values and np.allclose(values, 10_000, rtol=0.2)


def test_trials_do_not_share_an_output_directory(make_config, tmp_path: Path) -> None:
    agent.run_multiple_experiments(
        n_trials=2,
        base_seed=10,
        custom_config=make_config(checkpoint_interval=300),
        show_progress=False,
    )

    for seed in (10, 11):
        assert list((tmp_path / "runs" / f"seed_{seed}").glob("*_step_300.pt"))


def test_interrupting_a_trial_stops_the_sweep(make_config, monkeypatch) -> None:
    seeds: list[int] = []

    def interrupted(*, custom_config, progress_bar):
        seeds.append(custom_config.seed)
        return {"interrupted": True}

    monkeypatch.setattr(agent, "run_single_experiment", interrupted)
    agent.run_multiple_experiments(
        n_trials=3, base_seed=1, custom_config=make_config(), show_progress=False
    )

    assert seeds == [1]


def test_interrupting_the_final_evaluation_stops_the_sweep(
    make_config, monkeypatch
) -> None:
    from trading_rl.pipeline import experiment_runner

    evaluated: list[int] = []

    def _interrupt(**_):
        evaluated.append(1)
        raise KeyboardInterrupt

    monkeypatch.setattr(experiment_runner, "evaluate_all_splits", _interrupt)
    config = make_config()
    config.evaluation.skip_final_eval = False

    agent.run_multiple_experiments(
        n_trials=3, base_seed=1, custom_config=config, show_progress=False
    )

    assert len(evaluated) == 1
    (run,) = mlflow.search_runs(experiment_names=["lifecycle"], output_format="list")
    assert run.data.tags["interrupted"] == "true"


def test_interrupting_the_statistical_tests_keeps_the_split_and_stops_the_sweep(
    make_config, monkeypatch, tmp_path: Path
) -> None:
    from trading_rl.pipeline import evaluation

    calls: list[int] = []

    def _interrupt(**_):
        calls.append(1)
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluation, "run_statistical_tests_for_split", _interrupt)
    config = make_config()
    config.evaluation.skip_final_eval = False
    config.statistical_testing.enabled = True

    agent.run_multiple_experiments(
        n_trials=2, base_seed=1, custom_config=config, show_progress=False
    )

    assert len(calls) == 1
    (results,) = (tmp_path / "runs").rglob("results.json")
    assert "train" in results.read_text()


def test_training_runs_outside_the_main_thread(make_config) -> None:
    """The MCP server starts jobs in a worker thread."""
    outcome: list = []

    def _run() -> None:
        try:
            outcome.append(agent.run_single_experiment(make_config()))
        except BaseException as exc:
            outcome.append(exc)
        finally:
            mlflow.end_run()

    thread = threading.Thread(target=_run)
    thread.start()
    thread.join()

    assert isinstance(outcome[0], dict), outcome[0]
    assert outcome[0]["trainer"].total_count == 600


def test_ppo_uses_the_configured_entropy_weight_and_plots_its_policy(
    make_config,
) -> None:
    config = make_config("PPO")
    config.training.ppo.entropy_bonus = 0.15
    context = agent.build_training_context(config, create_mlflow_callback=False)
    trainer = context["trainer"]

    assert float(trainer.ppo_loss.entropy_coeff) == pytest.approx(0.15)
    plot = trainer._build_action_probabilities_plot(trainer.env, trainer.actor, 30)
    assert len(plot.data) == 30
    assert (plot.data["Upper"] > plot.data["Lower"]).all()
    assert plot.data["Mean"].abs().max() <= 1.0  # tanh-squashed (#1287)


def test_interrupt_in_later_split_keeps_finished_splits(monkeypatch):
    """#1145: Ctrl-C while rolling out 'test' must carry train/val results."""
    import pandas as pd
    import pytest

    from trading_rl.pipeline import evaluation as ev

    done = ev.PipelineSplitResult(
        final_reward=1.0,
        last_positions=[],
        evaluation_report=None,
        eval_steps=3,
        interrupted=False,
    )

    def fake_eval(*, split, **_kw):
        if split == "test":
            raise KeyboardInterrupt
        return done

    monkeypatch.setattr(ev, "evaluate_split", fake_eval)
    monkeypatch.setattr(
        ev.StrategyEvaluatorConfig,
        "from_experiment_config",
        staticmethod(
            lambda c: type(
                "C", (), {"reward_type": 0, "backend": 0, "periods_per_year": 1}
            )()
        ),
    )
    log = type("L", (), {"debug": lambda *a, **k: None})()
    df = pd.DataFrame()
    with pytest.raises(ev.EvaluationInterrupted) as ei:
        ev.evaluate_all_splits(
            trainer=None,
            train_df=df,
            val_df=df,
            test_df=df,
            config=None,
            algorithm="x",
            logs={},
            logger=log,
        )
    assert set(ei.value.split_results) == {"train", "val"}


def _per_symbol_inputs(tmp_path):
    import types

    import numpy as np
    import pandas as pd

    paths = []
    for sym in ("AAA", "BBB", "CCC"):
        (tmp_path / sym).mkdir()
        path = tmp_path / sym / f"{sym}_2024-01-02_x.parquet"
        pd.DataFrame(
            {"close": np.linspace(1, 2, 50)},
            index=pd.date_range("2024-01-02", periods=50, freq="min"),
        ).to_parquet(path)
        paths.append(str(path))
    cfg = types.SimpleNamespace(
        data=types.SimpleNamespace(
            val_data_paths=paths,
            filter_lob_levels=None,
            max_rows_per_file=None,
            warmup_rows=0,
            validation_size=None,
        ),
        env=types.SimpleNamespace(mode="mft", backend="tradingenv"),
    )
    log = types.SimpleNamespace(
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        opt=lambda **k: types.SimpleNamespace(error=lambda *a, **k: None),
    )
    return cfg, log


@pytest.mark.parametrize(
    "mode", ["stats_interrupt", "rollout_interrupt", "load_interrupt"]
)
def test_per_symbol_eval_stops_on_ctrl_c_and_keeps_finished_symbols(
    monkeypatch, tmp_path, mode
):
    """#1521: Ctrl-C must stop per-symbol eval and carry the finished symbols.

    load_interrupt (#1628): Ctrl-C while the next day file is being read.
    """
    from trading_rl.pipeline import evaluation as ev

    cfg, log = _per_symbol_inputs(tmp_path)
    from trading_rl.features import FeaturePipeline

    monkeypatch.setattr(
        ev, "resolve_feature_pipeline", lambda c, lg: FeaturePipeline([])
    )
    calls: list[str] = []
    if mode == "load_interrupt":
        real_read = ev.load_trading_data

        def interrupting_read(path, *a, **k):
            if "BBB" in str(path):
                raise KeyboardInterrupt
            return real_read(path, *a, **k)

        monkeypatch.setattr(ev, "load_trading_data", interrupting_read)

    def fake_eval(*, split, **_kw):
        calls.append(split)
        if mode == "rollout_interrupt" and split == "val__BBB":
            raise KeyboardInterrupt
        return ev.PipelineSplitResult(
            final_reward=1.0,
            last_positions=[],
            evaluation_report=None,
            interrupted=(mode == "stats_interrupt" and split == "val__BBB"),
            eval_steps=1,
        )

    monkeypatch.setattr(ev, "evaluate_split", fake_eval)
    with pytest.raises(ev.EvaluationInterrupted) as ei:
        ev.evaluate_per_symbol(
            trainer=None,
            config=cfg,
            feature_pipeline_state=None,
            algorithm="TD3",
            logs={},
            logger=log,
        )
    expected_calls = (
        ["val__AAA"] if mode == "load_interrupt" else ["val__AAA", "val__BBB"]
    )
    assert calls == expected_calls
    expected = {"val__AAA", "val__BBB"} if mode == "stats_interrupt" else {"val__AAA"}
    assert set(ei.value.split_results) == expected
