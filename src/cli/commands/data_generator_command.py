"""Data generator command implementation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from data_generator import PatternType
from data_generator._config import (
    check_sine_wave_size,
    default_output_name,
    random_walk_kwargs,
    sine_wave_kwargs,
    upward_drift_kwargs,
)

from .base_command import BaseCommand


@dataclass
class DataGenerationParams:
    """Parameters for data generation."""

    scenario: str | None = None
    source_dir: str | None = None
    output_dir: str | None = None
    source_file: str | None = None
    output_file: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    sample_size: int | None = None
    copy: bool = False
    list_files: bool = False


@dataclass
class SineWaveParams:
    """Sine wave pattern parameters."""

    enabled: bool = False
    n_periods: int | None = None
    samples_per_period: int | None = None
    base_price: float | None = None
    amplitude: float | None = None
    trend_slope: float | None = None
    volatility: float | None = None


@dataclass
class UpwardDriftParams:
    """Upward drift pattern parameters."""

    enabled: bool = False
    base_price: float | None = None
    drift_samples: int | None = None
    drift_rate: float | None = None
    drift_volatility: float | None = None
    drift_floor: float | None = None


@dataclass
class ScenarioDefaults:
    """Container for scenario-derived default values."""

    name: str | None = None
    path: Path | None = None
    pattern_type: str | None = None
    pattern: dict[str, Any] | None = None
    data: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.pattern is None:
            self.pattern = {}
        if self.data is None:
            self.data = {}


class DataGeneratorCommand(BaseCommand):
    """Command for generating synthetic price data."""

    def execute(
        self,
        params: DataGenerationParams,
        sine_wave: SineWaveParams,
        upward_drift: UpwardDriftParams,
        start_date: str | None = None,
    ) -> None:
        """Execute data generation command."""
        try:
            # Copying and listing read only the input/output locations. The MCP
            # tool takes these modes next to the sampling options, which were
            # then dropped silently, and a generator scenario even replaced the
            # copy with generated data (#1981).
            if params.copy or params.list_files:
                unused = {
                    "scenario": params.scenario,
                    "start_date": start_date or params.start_date,
                    "end_date": params.end_date,
                    "sample_size": params.sample_size,
                }
                given = [name for name, value in unused.items() if value is not None]
                if given:
                    mode = "copy" if params.copy else "list"
                    raise typer.BadParameter(
                        f"{mode} takes only an input and an output location; "
                        f"got {', '.join(given)}."
                    )

            # Load scenario defaults
            defaults = self._load_scenario_defaults(params.scenario)

            # Resolve generation flags
            sine_wave.enabled, upward_drift.enabled = self._derive_generation_flags(
                sine_wave.enabled, upward_drift.enabled, defaults.pattern_type
            )

            start = start_date or params.start_date
            generates_pattern = bool(
                sine_wave.enabled or upward_drift.enabled or defaults.pattern_type
            )
            if generates_pattern and (
                params.end_date or params.sample_size is not None or params.source_file
            ):
                # Generators produce exactly the configured rows and never read
                # an input file; these options only apply when sampling existing
                # data, so accepting them would silently ignore them (#1709).
                raise typer.BadParameter(
                    "--input, --end-date and --sample-size only apply when "
                    "sampling existing data, not with --kind or a generator config."
                )
            if (
                start
                and defaults.pattern_type
                and defaults.pattern_type
                not in {
                    PatternType.RANDOM_WALK,
                    PatternType.SINE_WAVE,
                    PatternType.UPWARD_DRIFT,
                }
                and not (sine_wave.enabled or upward_drift.enabled)
            ):
                raise typer.BadParameter(
                    f"--start-date is not supported for '{defaults.pattern_type}' "
                    "generator configs; set start_date in the config."
                )

            if (
                params.scenario
                and not defaults.pattern_type
                and (sine_wave.enabled or upward_drift.enabled)
            ):
                # Generating with --kind from a scenario that defines no
                # generator would silently use unrelated CLI defaults (#1915).
                raise typer.BadParameter(
                    f"Scenario '{params.scenario}' defines no generator "
                    "parameters (no data_generator section or data.data_config)."
                )

            self._reject_unused_pattern_options(
                sine_wave, upward_drift, defaults.pattern_type
            )

            # A path in output_file names the directory as well. A relative one
            # is joined onto output_dir; replacing it dropped the sub-path, so
            # "a" + "b/c.parquet" wrote a/c.parquet (#1919).
            if params.output_file and Path(params.output_file).parent != Path():
                target = Path(params.output_file)
                parent = target.parent
                if params.output_dir:
                    parent = Path(params.output_dir) / parent
                params.output_dir = str(parent)
                params.output_file = target.name
            # Only a generator config names its own output. The data_path of any
            # other scenario may be real data and must not be overwritten.
            if defaults.pattern_type:
                params.output_dir, params.output_file = self._resolve_output_targets(
                    params.output_dir, params.output_file, defaults.data
                )
                if params.output_file is None and defaults.path:
                    # Named after the config, not the pattern, so configs of
                    # one pattern do not overwrite each other (#1917).
                    params.output_file = default_output_name(defaults.path)

            # Initialize generator
            generator = self._create_generator(params, defaults)

            # Execute appropriate generation strategy
            if params.list_files:
                self._list_files(generator)
            elif defaults.pattern_type == PatternType.RANDOM_WALK:
                self._generate_random_walk(
                    generator,
                    defaults,
                    params.output_file,
                    start,
                    base_price=sine_wave.base_price,
                    volatility=sine_wave.volatility,
                )
            elif sine_wave.enabled:
                self._generate_sine_wave(
                    generator, sine_wave, defaults, params.output_file, start
                )
            elif upward_drift.enabled:
                self._generate_upward_drift(
                    generator, upward_drift, defaults, params.output_file, start
                )
            elif defaults.pattern_type and defaults.path:
                generator.generate_from_config(
                    str(defaults.path), output_file=params.output_file
                )
            elif params.copy:
                self._copy_data(generator, params)
            else:
                self._generate_synthetic_sample(generator, params, start_date)

        except Exception as e:
            self.handle_error(e, "Data generation")

    def _load_scenario_defaults(self, scenario: str | None) -> ScenarioDefaults:
        """Load scenario configuration from YAML."""
        if not scenario:
            return ScenarioDefaults()

        config_path = self._resolve_config_path(scenario)
        self.logger.info("read scenario defaults path={}", config_path)

        scenario_config = self.load_config(config_path)

        pattern_defaults = scenario_config.get("data_generator") or {}
        data_defaults = scenario_config.get("data") or {}
        if not pattern_defaults and data_defaults.get("data_config"):
            # A training scenario names its generator config in
            # data.data_config; reading only a top-level data_generator
            # section fell back to unrelated CLI defaults (#1915). The
            # scenario's own data_path stays the output target.
            config_path = self._resolve_data_config_path(
                str(data_defaults["data_config"]), config_path
            )
            self.logger.info("read generator config path={}", config_path)
            pattern_defaults = self.load_config(config_path).get("data_generator") or {}
            if not pattern_defaults:
                raise typer.BadParameter(
                    f"data_config {config_path} has no data_generator section"
                )
        raw_pattern = pattern_defaults.get("pattern_type")
        pattern_type = str(raw_pattern).lower() if raw_pattern else None

        return ScenarioDefaults(
            name=scenario,
            path=config_path,
            pattern_type=pattern_type,
            pattern=pattern_defaults,
            data=data_defaults,
        )

    def _resolve_config_path(self, scenario: str) -> Path:
        """Find the configuration file associated with a scenario string."""
        candidate_path = Path(scenario)

        search_paths = [
            candidate_path,
            Path("src/configs/scenarios") / scenario,
            Path("src/configs/scenarios") / f"{scenario}.yaml",
        ]

        for path in search_paths:
            if path.is_dir():
                path = path / "train.yaml"
            if path.is_file():
                return path.resolve()

        raise typer.BadParameter(
            f"Scenario '{scenario}' not found. Provide a valid path or name in src/configs/scenarios."
        )

    @staticmethod
    def _resolve_data_config_path(data_config: str, scenario_path: Path) -> Path:
        """Locate a scenario's ``data.data_config`` file.

        Shipped scenarios give the path relative to the repository root (the
        working directory); a path relative to the scenario file is also
        accepted.

        Raises
        ------
        typer.BadParameter
            If the file exists in neither place.
        """
        candidate = Path(data_config)
        for path in (candidate, scenario_path.parent / candidate):
            if path.is_file():
                return path.resolve()
        raise typer.BadParameter(
            f"data_config '{data_config}' of scenario {scenario_path} not found"
        )

    @staticmethod
    def _reject_unused_pattern_options(
        sine_wave: SineWaveParams,
        upward_drift: UpwardDriftParams,
        pattern_type: str | None,
    ) -> None:
        """Error on pattern options the resolved pattern would silently drop (#1292)."""
        given = {
            "--n-periods": ("n_periods", sine_wave.n_periods),
            "--samples-per-period": (
                "samples_per_period",
                sine_wave.samples_per_period,
            ),
            "--base-price": ("base_price", sine_wave.base_price),
            "--amplitude": ("amplitude", sine_wave.amplitude),
            "--trend-slope": ("trend_slope", sine_wave.trend_slope),
            "--volatility": ("volatility", sine_wave.volatility),
            "--drift-samples": ("drift_samples", upward_drift.drift_samples),
            "--drift-rate": ("drift_rate", upward_drift.drift_rate),
            "--drift-volatility": ("drift_volatility", upward_drift.drift_volatility),
            "--drift-floor": ("drift_floor", upward_drift.drift_floor),
        }
        if pattern_type == PatternType.RANDOM_WALK:
            used = {"base_price", "volatility"}
        elif sine_wave.enabled:
            used = {
                "n_periods",
                "samples_per_period",
                "base_price",
                "amplitude",
                "trend_slope",
                "volatility",
            }
        elif upward_drift.enabled:
            used = {
                "base_price",
                "drift_samples",
                "drift_rate",
                "drift_volatility",
                "drift_floor",
            }
        else:
            # Other config patterns, and sampling or copying existing data,
            # take none of these options (#1701).
            used = set()
        unused = [
            flag
            for flag, (key, value) in given.items()
            if value is not None and key not in used
        ]
        if unused:
            raise typer.BadParameter(
                f"{', '.join(unused)} not used by the '{pattern_type or 'selected'}' "
                "pattern; set it in the config (upward drift takes "
                "--drift-volatility, not --volatility)."
            )

    def _derive_generation_flags(
        self, explicit_sine: bool, explicit_drift: bool, pattern_type: str | None
    ) -> tuple[bool, bool]:
        """Resolve which synthetic pattern to generate, combining CLI flags with scenario defaults."""
        sine_wave = explicit_sine
        upward_drift = explicit_drift

        if pattern_type == PatternType.SINE_WAVE:
            if upward_drift and not sine_wave:
                raise typer.BadParameter(
                    "Scenario requires sine wave generation but --kind upward-drift was given."
                )
            sine_wave = True
            upward_drift = False
        elif pattern_type == PatternType.UPWARD_DRIFT:
            if sine_wave and not upward_drift:
                raise typer.BadParameter(
                    "Scenario requires upward drift generation but --kind sine-wave was given."
                )
            upward_drift = True
            sine_wave = False
        elif pattern_type and (explicit_sine or explicit_drift):
            # --kind only names sine-wave and upward-drift, so for every other
            # config pattern it contradicts the config (#1378).
            kind = "sine-wave" if explicit_sine else "upward-drift"
            raise typer.BadParameter(
                f"Config generates '{pattern_type}' but --kind {kind} was given."
            )

        return sine_wave, upward_drift

    def _create_generator(
        self, params: DataGenerationParams, defaults: ScenarioDefaults
    ):
        """Create and configure data generator."""
        from data_generator import PriceDataGenerator
        from trading_rl.config import REPO_ROOT

        source_dir = params.source_dir or "data/raw/binance"
        if params.list_files and params.source_dir is None:
            # Listing the default must not depend on the cwd (#1950).
            source_dir = str(REPO_ROOT / "data" / "raw" / "binance")
        output_dir, _ = self._resolve_output_targets(
            params.output_dir, params.output_file, defaults.data
        )
        output_dir = output_dir or "data/raw/synthetic"

        return PriceDataGenerator(
            source_dir=source_dir,
            output_dir=output_dir,
            create_output_dir=not params.list_files,
        )

    def _resolve_output_targets(
        self,
        output_dir: str | None,
        output_file: str | None,
        data_defaults: dict[str, Any],
    ) -> tuple[str | None, str | None]:
        """Derive output directory and filename from CLI args and scenario defaults."""
        if output_file is None and data_defaults.get("data_path"):
            data_path = Path(str(data_defaults["data_path"]))
            if data_path.name:
                output_file = data_path.name
            parent_dir = data_path.parent
            if output_dir is None and str(parent_dir) not in {"", "."}:
                output_dir = str(parent_dir)

        return output_dir, output_file

    def _list_files(self, generator) -> None:
        """List available source files."""
        # Console, not logger: the MCP tool returns the console buffer, and
        # `data list` must print regardless of LOG_LEVEL.
        if not Path(generator.source_dir).is_dir():
            # An empty listing with exit 0 hides a wrong --input or cwd (#1950).
            raise FileNotFoundError(
                f"source directory does not exist: {generator.source_dir}"
            )
        source_files = generator.list_source_files()
        if not source_files:
            self.console.print("No parquet files found in source directory")
        else:
            self.console.print("Available source files:")
            for f in source_files:
                self.console.print(f"  - {f}", markup=False, highlight=False)

    def _generate_sine_wave(
        self,
        generator,
        sine_wave: SineWaveParams,
        defaults: ScenarioDefaults,
        output_file: str | None,
        start_date: str | None = None,
    ) -> None:
        """Generate sine wave pattern."""
        output_file_name = output_file or "sine_wave_pattern.parquet"
        sine_params = self._collect_sine_wave_params(
            sine_wave, defaults.pattern, start_date
        )
        if sine_wave.n_periods is None and sine_wave.samples_per_period is None:
            # A config's n_samples must agree with its own period settings, as
            # in dispatch_from_config (#1310, #1632). Explicit CLI sizes win.
            check_sine_wave_size(
                defaults.pattern.get("n_samples"),
                sine_params["n_periods"],
                sine_params["samples_per_period"],
            )

        df = generator.generate_sine_wave_pattern(
            output_file=output_file_name, **sine_params
        )
        self.logger.info("generate sine wave pattern rows={}", len(df))

    def _collect_sine_wave_params(
        self,
        sine_wave: SineWaveParams,
        pattern_defaults: dict[str, Any],
        start_date: str | None = None,
    ) -> dict[str, Any]:
        """Build sine wave generator arguments: CLI options over the config.

        Config values and defaults come from ``sine_wave_kwargs``, the same
        reader ``generate_from_config`` uses (#1916).
        """
        return self._override(
            sine_wave_kwargs(pattern_defaults),
            n_periods=sine_wave.n_periods,
            samples_per_period=sine_wave.samples_per_period,
            base_price=sine_wave.base_price,
            amplitude=sine_wave.amplitude,
            trend_slope=sine_wave.trend_slope,
            volatility=sine_wave.volatility,
            start_date=start_date,
        )

    @staticmethod
    def _override(kwargs: dict[str, Any], **cli_values: Any) -> dict[str, Any]:
        """Return ``kwargs`` updated with the CLI values that were given."""
        return {
            **kwargs,
            **{key: value for key, value in cli_values.items() if value is not None},
        }

    def _generate_upward_drift(
        self,
        generator,
        upward_drift: UpwardDriftParams,
        defaults: ScenarioDefaults,
        output_file: str | None,
        start_date: str | None = None,
    ) -> None:
        """Generate upward drift pattern."""
        output_file_name = output_file or "upward_drift_pattern.parquet"
        drift_params = self._collect_upward_drift_params(
            upward_drift, defaults.pattern, start_date
        )

        df = generator.generate_upward_drift_pattern(
            output_file=output_file_name, **drift_params
        )
        self.logger.info("generate upward drift pattern rows={}", len(df))

    def _collect_upward_drift_params(
        self,
        upward_drift: UpwardDriftParams,
        pattern_defaults: dict[str, Any],
        start_date: str | None = None,
    ) -> dict[str, Any]:
        """Build upward drift generator arguments: CLI options over the config."""
        return self._override(
            upward_drift_kwargs(pattern_defaults),
            n_samples=upward_drift.drift_samples,
            base_price=upward_drift.base_price,
            drift_rate=upward_drift.drift_rate,
            volatility=upward_drift.drift_volatility,
            pullback_floor=upward_drift.drift_floor,
            start_date=start_date,
        )

    def _generate_random_walk(
        self,
        generator,
        defaults: ScenarioDefaults,
        output_file: str | None,
        start_date: str | None = None,
        base_price: float | None = None,
        volatility: float | None = None,
    ) -> None:
        """Generate a driftless random walk (the white-noise negative control)."""
        output_file_name = output_file or "random_walk_pattern.parquet"
        kwargs = self._override(
            random_walk_kwargs(defaults.pattern or {}),
            base_price=base_price,
            volatility=volatility,
            start_date=start_date,
        )
        df = generator.generate_random_walk_pattern(
            output_file=output_file_name, **kwargs
        )
        self.logger.info("generate random walk pattern rows={}", len(df))

    def _copy_data(self, generator, params: DataGenerationParams) -> None:
        """Copy data without modifications."""
        if not params.source_file:
            raise typer.BadParameter("data copy needs --input FILE")
        generator.copy_data(params.source_file, params.output_file)

    def _generate_synthetic_sample(
        self, generator, params: DataGenerationParams, start_date: str | None
    ) -> None:
        """Generate synthetic data sample."""
        if not params.source_file:
            self.console.print(
                "[bold red]Give --input FILE (see `data list`), a SCENARIO or --kind"
                "[/bold red]"
            )
            raise typer.Exit(1)

        df = generator.generate_synthetic_sample(
            source_file=params.source_file,
            output_file=params.output_file,
            start_date=start_date or params.start_date,
            end_date=params.end_date,
            sample_size=params.sample_size,
        )
        self.logger.info("generate synthetic data rows={}", len(df))
