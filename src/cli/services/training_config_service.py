"""Prepare training configuration independently of CLI presentation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from logger import get_logger
from trading_rl import ExperimentConfig

from .config_validation_service import ValidationReport, validate_experiment_config

logger = get_logger(__name__)

ConfigLoader = Callable[[str | Path, str, list[str] | None], ExperimentConfig]
SeedResolver = Callable[[int | None], int]

# Matches the training step encoded in both checkpoint filename conventions:
# "{prefix}_checkpoint_step_<N>.pt" and
# "{prefix}_checkpoint_interrupt_step_<N>_<timestamp>.pt".


def overrides_seed(config_overrides: list[str] | None) -> bool:
    """Whether a ``--config-override`` dotlist sets the top-level ``seed``."""
    return any(
        item.split("=", 1)[0].strip().lstrip("+~") == "seed"
        for item in config_overrides or []
    )


def adopt_trial_dir_seed(
    config: ExperimentConfig,
    checkpoint: str | Path,
    *,
    seed_overridden: bool = False,
) -> None:
    """Adopt the seed (and sweep log_dir) a checkpoint was trained with.

    A sweep stores trial ``N`` under ``<log_dir>/seed_<seed>``. The seed drives
    the rotated/random eval symbol and benchmark seeds, so a checkpoint from a
    trial must run with that trial's seed, not the YAML default, unless the user
    set one explicitly (#1935). Checkpoints
    outside a ``seed_<N>`` directory directly under ``log_dir`` use the seed
    stored in the checkpoint instead, unless the user set one explicitly
    (#1845); a run trained with ``--config-override seed=N`` writes into the
    normal log_dir.

    Parameters
    ----------
    config : ExperimentConfig
        Configuration mutated in place (``seed`` and ``logging.log_dir``).
    checkpoint : str or Path
        Checkpoint file that will be loaded.
    seed_overridden : bool, default False
        Whether the user passed a seed explicitly; it then wins over both the
        ``seed_<N>`` trial seed and the checkpoint's stored seed, which only
        trigger a warning.
    """
    log_dir = Path(config.logging.log_dir)
    trial_dir = Path(checkpoint).parent
    seed = trial_dir.name.removeprefix("seed_")
    if trial_dir.parent.resolve() == log_dir.resolve() and seed.isdigit():
        # The log_dir still follows the trial so outputs land next to its
        # checkpoint; only the seed yields to an explicit override (#1935).
        config.logging.log_dir = str(trial_dir)
        if not seed_overridden:
            config.seed = int(seed)
        elif int(seed) != config.seed:
            logger.warning(
                "seed override differs from trial seed seed={} trial_seed={}",
                config.seed,
                int(seed),
            )
        return

    from trading_rl.trainers.checkpointing import _read_checkpoint

    stored = _read_checkpoint(Path(checkpoint)).get("seed")
    if stored is None or int(stored) == config.seed:
        return
    if seed_overridden:
        logger.warning(
            "seed override differs from checkpoint seed seed={} checkpoint_seed={}",
            config.seed,
            int(stored),
        )
        return
    logger.info(
        "adopt checkpoint seed seed={} config_seed={}", int(stored), config.seed
    )
    config.seed = int(stored)


@dataclass(frozen=True)
class TrainingConfigRequest:
    """Inputs that affect training configuration and checkpoint selection."""

    config_file: Path | None = None
    scenario: str | None = None
    config_overrides: list[str] | None = None
    experiment_name: str | None = None
    seed: int | None = None
    max_steps: int | None = None
    checkpoint_path: Path | None = None
    from_checkpoint: Path | None = None
    from_last_checkpoint: bool = False


@dataclass(frozen=True)
class PreparedTrainingConfig:
    """Prepared domain config and resolved runtime inputs."""

    config: ExperimentConfig
    checkpoint_path: Path | None
    validation: ValidationReport


class TrainingConfigService:
    """Load, override, validate, and resolve checkpoint inputs for training."""

    def __init__(
        self,
        validate: Callable[
            [ExperimentConfig], ValidationReport
        ] = validate_experiment_config,
    ) -> None:
        self._validate = validate

    def prepare(
        self,
        request: TrainingConfigRequest,
        *,
        load_config: ConfigLoader,
        resolve_seed: SeedResolver,
    ) -> PreparedTrainingConfig:
        """Return a validated configuration and resolved checkpoint path."""
        config = self._load(request, load_config)
        if request.experiment_name:
            config.experiment_name = request.experiment_name
        if request.seed is not None:
            config.seed = request.seed
        if request.max_steps is not None:
            config.training.max_steps = request.max_steps
        config.seed = resolve_seed(config.seed)

        validation = self._validate(config)
        checkpoint_path = self._resolve_checkpoint(config, request)
        return PreparedTrainingConfig(config, checkpoint_path, validation)

    @staticmethod
    def _load(
        request: TrainingConfigRequest, load_config: ConfigLoader
    ) -> ExperimentConfig:
        if request.config_file and request.scenario:
            raise ValueError("Give a scenario or a config file, not both.")
        source: str | Path | None = request.config_file or request.scenario
        if source is not None:
            return load_config(source, "train", request.config_overrides)
        if request.config_overrides:
            raise ValueError("--config-override needs a SCENARIO.")
        if (
            request.checkpoint_path
            or request.from_checkpoint
            or request.from_last_checkpoint
        ):
            # A checkpoint stores no config; the defaults would build an
            # unrelated trainer (and download BTC data) before loading it.
            raise ValueError(
                "Resuming from a checkpoint needs the SCENARIO (or config file) "
                "the checkpoint was trained with."
            )
        return ExperimentConfig()

    @staticmethod
    def _resolve_checkpoint(
        config: ExperimentConfig, request: TrainingConfigRequest
    ) -> Path | None:
        if request.from_checkpoint and request.from_last_checkpoint:
            raise ValueError(
                "Use only one of --from-checkpoint or --from-last-checkpoint."
            )
        chosen = request.checkpoint_path or request.from_checkpoint
        if chosen is None and not request.from_last_checkpoint:
            return None

        log_dir = Path(config.logging.log_dir)
        if chosen is None:
            from trading_rl.trainers.checkpointing import (
                experiment_checkpoints,
                latest_run_checkpoint,
            )

            # Another algorithm's run can share the experiment name (#1841).
            matches = experiment_checkpoints(
                log_dir,
                config.experiment_name,
                algorithm=getattr(config.training, "algorithm", None),
            )
            if not matches:
                raise FileNotFoundError(
                    f"No checkpoints found for {config.experiment_name} in {log_dir}"
                )
            chosen = latest_run_checkpoint(matches)

        adopt_trial_dir_seed(
            config,
            chosen,
            seed_overridden=request.seed is not None
            or overrides_seed(request.config_overrides),
        )
        return chosen
