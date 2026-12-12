"""Bugs found by running areas that had only been read before."""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import typer
from rich.console import Console

from cli.commands.data_generator_command import (
    DataGenerationParams,
    DataGeneratorCommand,
    SineWaveParams,
    UpwardDriftParams,
)
from cli.commands.feature_research_command import (
    FeatureResearchCommand,
    FeatureResearchParams,
)
from data_generator import PriceDataGenerator
from logger import get_logger
from trading_rl.config import ExperimentConfig
from trading_rl.data.hft import ensure_unique_index_for_hft_tradingenv
from trading_rl.data.loading import (
    build_feature_pipeline_with_state,
    dump_pipeline_state,
    with_symbol_states,
)
from trading_rl.data.validation import DataValidator
from trading_rl.data_fetchers.download_tracker import DownloadTracker
from trading_rl.data_fetchers.stock_fetcher import StockDataFetcher
from trading_rl.data_utils import build_prepared_dataset
from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder, EnvBuildParams
from trading_rl.envs.latency import held_actions
from trading_rl.evaluation.benchmark_table import build_bench_out
from trading_rl.evaluation.benchmarks import BenchmarkEngine
from trading_rl.evaluation.evaluator import StrategyEvaluator, StrategyEvaluatorConfig
from trading_rl.evaluation.policy_loader import PolicyLoader
from trading_rl.features.base import FeatureConfig
from trading_rl.features.pipeline import FeaturePipeline
from trading_rl.features.selector import _select_features_conditional_ic
from trading_rl.pipeline.evaluation import build_evaluation_context_for_split
from trading_rl.train_trading_agent import build_training_context

_LOG = get_logger(__name__)


def _prices(n: int = 400, seed: int = 0, start: str = "2024-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(rng.normal(0, 0.01, n).cumsum())
    width = 1 + rng.uniform(0, 0.01, n)
    columns = {"open": close, "high": close * width, "low": close / width}
    columns["close"] = close
    volume = rng.uniform(1.0, 2.0, n)  # varying: a constant feature is rejected
    index = pd.date_range(start, periods=n, freq="s")
    return pd.DataFrame(columns | {"volume": volume}, index=index)


def _lag(**options) -> FeatureConfig:
    params = {"column": "close", "lag": 1}
    return FeatureConfig(name="x", feature_type="return_lag", params=params, **options)


def _anytrading_config(backend: str, reward_type: str) -> ExperimentConfig:
    config = ExperimentConfig()
    config.training.algorithm = "PPO"
    config.env.backend = backend
    config.env.positions = [0, 1]
    config.env.reward_type = reward_type
    config.evaluation.eval_steps = 10_000
    return config


@pytest.mark.parametrize("backend", ["gym_anytrading.forex", "gym_anytrading.stocks"])
@pytest.mark.parametrize("reward_type", ["log_return", "differential_sharpe"])
def test_anytrading_evaluation_covers_the_traded_rows(backend, reward_type) -> None:
    """Returns exist for every reward, and benchmarks start where trading does."""
    config = _anytrading_config(backend, reward_type)
    split = build_evaluation_context_for_split(
        split="test", df=_prices(), config=config
    )
    always_long = torch.tensor([0, 1])
    evaluator = StrategyEvaluator(
        env_factory=None,
        policy=lambda td: td.set("action", always_long),
        config=StrategyEvaluatorConfig(
            backend=backend,
            reward_type=reward_type,
            max_steps=split.max_steps,
            enable_plots=False,
        ),
    )
    rollout = split.env.rollout(split.max_steps, evaluator.policy)
    series = evaluator._extract_return_series(split.env, rollout, split.max_steps)
    returns = series.to_simple().values

    assert len(returns) == len(split.df) - 1
    out = build_bench_out(
        returns,
        [BenchmarkEngine.buy_and_hold(split.df["close"])],
        split.max_steps,
        252,
    )
    # The episode opens short for one step; afterwards it is buy-and-hold.
    benchmark = BenchmarkEngine.buy_and_hold(split.df["close"]).compute_returns(999)
    np.testing.assert_allclose(returns[1:], benchmark[1:], atol=1e-5)
    assert out["buy_and_hold"]["relative_metrics"]["beta"] > 0.9


def test_windowed_ppo_policy_loads(tmp_path: Path) -> None:
    _prices().to_parquet(tmp_path / "d.parquet")
    config = _anytrading_config("gym_anytrading.forex", "log_return")
    config.data.data_path = str(tmp_path / "d.parquet")
    config.data.train_size, config.data.validation_size = 200, 100
    config.data.feature_cache_dir, config.data.warmup_rows = None, 0
    config.training.max_steps = 200
    config.training.ipc_enabled = False
    context = build_training_context(config, create_mlflow_callback=False)
    trainer = context["trainer"]
    trainer.save_checkpoint(str(tmp_path / "p.pt"))
    loaded = PolicyLoader.from_checkpoint(str(tmp_path / "p.pt"))
    observation = trainer.env.reset()

    with torch.no_grad():
        torch.testing.assert_close(
            loaded(observation.clone())["probs"],
            trainer.actor(observation.clone())["probs"],
        )


@pytest.mark.parametrize("algorithm", ["SAC", "RECURRENT_PPO"])
def test_continuous_policies_reject_discrete_backends(algorithm: str) -> None:
    config = ExperimentConfig()
    config.training.algorithm = algorithm
    config.env.backend = "gym_trading_env.discrete"
    builder = AlgorithmicEnvironmentBuilder()

    with pytest.raises(ValueError, match="requires one of these backends"):
        builder._resolve_backend(EnvBuildParams.from_config(config))


def test_held_actions_follow_the_throttle() -> None:
    actions = np.arange(7.0)

    assert held_actions(actions, 3).tolist() == [0, 0, 0, 3, 3, 3, 6]
    assert held_actions(actions, 1) is actions


@pytest.mark.parametrize(
    "options",
    [
        {"use_time_weights": True},
        {"normalization_method": "rolling", "rolling_window": 20},
        {"normalization_method": "global"},
        {"reset_on_session_break": False},
    ],
)
def test_scaler_state_survives_a_checkpoint(tmp_path: Path, options: dict) -> None:
    train, test = _prices(), _prices(100, seed=1, start="2024-01-02")
    fitted = FeaturePipeline([_lag(**options)])
    fitted.fit(train)
    torch.save({"state": dump_pipeline_state(fitted)}, tmp_path / "c.pt")
    state = torch.load(tmp_path / "c.pt", weights_only=True)["state"]

    fresh = FeaturePipeline([_lag(**options)])
    # The running scaler of a second feature makes the state non-empty.
    build_feature_pipeline_with_state(fresh, feature_pipeline_state=state or {"_": {}})

    pd.testing.assert_frame_equal(fresh.transform(test), fitted.transform(test))


def test_each_symbol_gets_its_own_statistics() -> None:
    states = {}
    for symbol, scale in (("AAPL", 1.0), ("MSFT", 10.0)):
        frame = _prices()
        frame["close"] = 100 + (frame["close"] - 100) * scale
        pipeline = FeaturePipeline([_lag(reset_on_session_break=False)])
        pipeline.fit(frame)
        states[symbol] = dump_pipeline_state(pipeline)
    saved = with_symbol_states(states["AAPL"], states)

    for symbol, expected in (("MSFT", "MSFT"), ("AAPL", "AAPL"), ("NEW", "AAPL")):
        pipeline = FeaturePipeline([_lag(reset_on_session_break=False)])
        build_feature_pipeline_with_state(
            pipeline, feature_pipeline_state=saved, symbol=symbol
        )
        assert dump_pipeline_state(pipeline) == states[expected]


def test_differences_of_unsigned_sizes_do_not_wrap() -> None:
    feature = FeatureConfig(
        name="d",
        feature_type="column_diff",
        params={"column": "bid_sz_00"},
        normalize=False,
    )
    sizes = pd.DataFrame({"bid_sz_00": np.array([20, 2, 5], dtype=np.uint32)})
    pipeline = FeaturePipeline([feature])
    pipeline.fit(sizes)

    assert pipeline.transform(sizes)["feature_d"].tolist() == [0, -18, 3]


def test_cached_dataset_serves_the_selected_symbol(tmp_path: Path) -> None:
    paths = {"train": [], "val": []}
    for i, symbol in enumerate(("AAA", "BBB")):
        for kind, day in (("train", "2026-02-25"), ("val", "2026-03-02")):
            path = tmp_path / symbol / f"{symbol}_{day}.parquet"
            path.parent.mkdir(exist_ok=True)
            frame = _prices(300, seed=i, start=f"{day} 14:30")
            (frame + 1_000 * i).to_parquet(path)
            paths[kind].append(str(path))
    (tmp_path / "f.yaml").write_text(
        "features:\n"
        "  - {name: x, feature_type: return_lag, params: {column: close, lag: 1}}\n"
    )

    def _first_close(selection: str, seed: int) -> float:
        config = ExperimentConfig.from_dict(
            {
                "seed": seed,
                "data": {
                    "data_paths": paths["train"],
                    "val_data_paths": paths["val"],
                    "train_size": None,
                    "feature_config": str(tmp_path / "f.yaml"),
                    "feature_cache_dir": None,
                    "prepared_data_dir": str(tmp_path / "prepared"),
                    "memmap_dir": str(tmp_path / "memmap"),
                    "warmup_rows": 0,
                    "eval_symbol_selection": selection,
                },
                "env": {"backend": "tradingenv", "price_column": "close"},
                "logging": {"log_dir": str(tmp_path / "logs")},
            }
        )
        dataset = build_prepared_dataset(config, _LOG)
        return float(dataset.val_df.iloc[:1]["close"].iloc[0])

    assert _first_close("rotated", seed=1) > 900  # builds the cache with BBB
    assert _first_close("first", seed=1) < 900


def test_split_inside_a_timestamp_burst_keeps_the_order() -> None:
    index = pd.DatetimeIndex(["2026-03-02 14:30"] * 30)
    frame = pd.DataFrame({"x": range(30)}, index=index)
    config = SimpleNamespace(env=SimpleNamespace(mode="hft", backend="tradingenv"))

    splits = ensure_unique_index_for_hft_tradingenv(
        frame[:10], frame[10:20], frame[20:], config, _LOG
    )

    joined = pd.concat(splits)
    assert joined.index.is_monotonic_increasing and joined.index.is_unique
    assert joined["x"].tolist() == list(range(30))


def test_validator_checks_the_filtered_depth() -> None:
    n = 6
    columns = {
        f"{side}_{kind}_{level:02d}": np.ones(n)
        for side in ("bid", "ask")
        for kind in ("px", "sz")
        for level in range(7)
    }
    frame = pd.DataFrame(columns)
    frame["bid_sz_06"] = np.arange(n)  # changes only below level 5
    validator = DataValidator()

    validator.check_lob_delta(frame, frame, frame, levels=7)
    with pytest.raises(ValueError, match="unchanged"):
        validator.check_lob_delta(frame, frame, frame, levels=5)


def test_features_that_differ_by_a_constant_are_redundant() -> None:
    rng = np.random.default_rng(0)
    target = pd.Series(rng.normal(size=2_000))
    signal = target + rng.normal(size=2_000)
    features = pd.DataFrame({"a": signal, "b": signal + 5.0})
    scores = pd.DataFrame({"feature": ["a", "b"], "icir": [1.0, 0.9]})

    chosen = _select_features_conditional_ic(scores, features, target, 2, 0.02)

    assert chosen == ["a"]


def test_research_overrides_reach_the_right_config() -> None:
    command = FeatureResearchCommand(Console(file=io.StringIO()))
    config = command._load_config(
        FeatureResearchParams(
            scenario="pooled/td3_h2_fees_0_dsr",
            config_overrides=["research.top_k=3", "data.filter_lob_levels=4"],
        )
    )

    assert config.research.top_k == 3
    assert config.data.filter_lob_levels == 4


def test_parallel_downloads_can_be_recorded(tmp_path: Path) -> None:
    tracker = DownloadTracker(cache_dir=str(tmp_path))

    def _record(i: int) -> None:
        tracker.record_download([f"S{i}"], "a", "b", "databento", [])

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(_record, range(200)))

    assert len(DownloadTracker(cache_dir=str(tmp_path)).cache) == 200


def test_minute_bars_are_combined_into_the_requested_timeframe(tmp_path: Path) -> None:
    bars = pd.DataFrame(
        {"open": 1.0, "high": np.arange(120.0), "low": 0.5, "close": 2.0, "volume": 1},
        index=pd.date_range("2026-03-02 14:00", periods=120, freq="min"),
    )

    hourly = StockDataFetcher(output_dir=str(tmp_path))._convert_to_ohlcv(
        bars, "ohlcv-1m", "1h"
    )

    assert hourly["high"].tolist() == [59.0, 119.0]
    assert hourly["volume"].tolist() == [60, 60]


_GENERATOR_CONFIGS = Path(__file__).resolve().parents[1] / "src" / "configs" / "data"


@pytest.mark.parametrize(
    ("name", "gap"), [("sine_wave_hft", "1s"), ("mean_reversion", "1h")]
)
def test_data_generate_honours_the_config(tmp_path: Path, name: str, gap: str) -> None:
    DataGeneratorCommand(Console(file=io.StringIO())).execute(
        DataGenerationParams(
            scenario=str(_GENERATOR_CONFIGS / f"{name}.yaml"),
            output_file=str(tmp_path / "sub" / "out.parquet"),
        ),
        SineWaveParams(),
        UpwardDriftParams(),
    )

    frame = pd.read_parquet(tmp_path / "sub" / "out.parquet")
    assert frame.index[1] - frame.index[0] == pd.Timedelta(gap)


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_end_date_covers_the_whole_day(tmp_path: Path, tz: str | None) -> None:
    index = pd.date_range("2024-03-30", "2024-04-01 23:00", freq="h", tz=tz)
    pd.DataFrame({"close": 1.0}, index=index).to_parquet(tmp_path / "in.parquet")
    generator = PriceDataGenerator(str(tmp_path), str(tmp_path))

    def _last(end_date: str) -> str:
        frame = generator.generate_synthetic_sample(
            "in.parquet", "out.parquet", end_date=end_date
        )
        return f"{frame.index[-1]:%Y-%m-%d %H:%M}"

    assert _last("2024-03-31") == "2024-03-31 23:00"
    assert _last("2024-03-31 05:00") == "2024-03-31 05:00"


def test_failed_nlv_extraction_does_not_fall_back_to_scaled_reward(monkeypatch) -> None:
    """On tradingenv the reward is scaled and clipped; treating it as a log
    return after a failed NLV extraction (bankruptcy) gave bogus metrics
    (issue #978)."""
    from tensordict import TensorDict

    from trading_rl.evaluation import evaluator as evaluator_module

    monkeypatch.setattr(
        evaluator_module, "extract_tradingenv_return_series", lambda env, n: None
    )
    rollout = TensorDict(
        {"next": TensorDict({"reward": torch.tensor([[-9.0], [-9.0]])}, [2])}, [2]
    )

    def extract(backend: str):
        evaluator = StrategyEvaluator(
            env_factory=None,
            policy=None,
            config=StrategyEvaluatorConfig(
                backend=backend,
                reward_type="log_return",
                max_steps=2,
                enable_plots=False,
            ),
        )
        return evaluator._extract_return_series(object(), rollout, 2)

    assert extract("tradingenv") is None


def _generate_kind(tmp_path: Path, **kwargs):
    params = DataGenerationParams(
        output_file=str(tmp_path / "out.parquet"),
        start_date=kwargs.pop("start_date", None),
        end_date=kwargs.pop("end_date", None),
    )
    sine = SineWaveParams(enabled=kwargs.pop("sine", False))
    drift = UpwardDriftParams(
        enabled=kwargs.pop("drift", False), base_price=kwargs.pop("base_price", None)
    )
    command = DataGeneratorCommand(Console(file=io.StringIO()))
    return command, params, sine, drift


@pytest.mark.parametrize("kind", ["sine", "drift"])
def test_data_generate_kind_honours_start_date(tmp_path: Path, kind: str) -> None:
    command, params, sine, drift = _generate_kind(
        tmp_path, start_date="2020-01-01", **{kind: True}
    )
    command.execute(params, sine, drift, params.start_date)

    frame = pd.read_parquet(tmp_path / "out.parquet")
    assert str(frame.index[0].date()) == "2020-01-01"


def test_data_generate_upward_drift_honours_base_price(tmp_path: Path) -> None:
    command, params, sine, drift = _generate_kind(
        tmp_path, drift=True, base_price=100.0
    )
    command.execute(params, sine, drift)

    frame = pd.read_parquet(tmp_path / "out.parquet")
    assert frame["close"].iloc[0] < 1000.0


def test_data_generate_kind_rejects_end_date(tmp_path: Path) -> None:
    command, params, sine, drift = _generate_kind(
        tmp_path, sine=True, end_date="2020-02-01"
    )
    # handle_error converts the BadParameter into a failed command.
    with pytest.raises(typer.Exit):
        command.execute(params, sine, drift)
    assert not (tmp_path / "out.parquet").exists()
