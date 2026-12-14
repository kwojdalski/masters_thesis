"""Prepare training configuration independently of CLI presentation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from trading_rl import ExperimentConfig

from .config_validation_service import ValidationReport, validate_experiment_config

ConfigLoader = Callable[[str | Path, str, list[str] | None], ExperimentConfig]
SeedResolver = Callable[[int | None], int]

# Matches the training step encoded in both checkpoint filename conventions:
# "{prefix}_checkpoint_step_<N>.pt" and
# "{prefix}_checkpoint_interrupt_step_<N>_<timestamp>.pt".


def adopt_trial_dir_seed(config: ExperimentConfig, checkpoint: str | Path) -> None:
    """Adopt the seed and log_dir of the sweep trial that owns a checkpoint.

    A sweep stores trial ``N`` under ``<log_dir>/seed_<seed>``. The seed drives
    the rotated/random eval symbol and benchmark seeds, so a checkpoint from a
    trial must run with that trial's seed, not the YAML default. Checkpoints
    outside a ``seed_<N>`` directory directly under ``log_dir`` leave the config
    untouched.

    Parameters
    ----------
    config : ExperimentConfig
        Configuration mutated in place (``seed`` and ``logging.log_dir``).
    checkpoint : str or Path
        Checkpoint file that will be loaded.
    """
    log_dir = Path(config.logging.log_dir)
    trial_dir = Path(checkpoint).parent
    seed = trial_dir.name.removeprefix("seed_")
    if trial_dir.parent.resolve() == log_dir.resolve() and seed.isdigit():
        config.logging.log_dir = str(trial_dir)
        config.seed = int(seed)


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

            matches = experiment_checkpoints(log_dir, config.experiment_name)
            if not matches:
                raise FileNotFoundError(
                    f"No checkpoints found for {config.experiment_name} in {log_dir}"
                )
            chosen = latest_run_checkpoint(matches)

        adopt_trial_dir_seed(config, chosen)
        return chosen
