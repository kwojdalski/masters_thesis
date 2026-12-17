"""Config and parameter logging helpers for MLflow."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import mlflow

from logger import get_logger as get_project_logger
from trading_rl.callbacks._tmp import private_tmp_dir


def _to_yaml_serializable(obj):
    """Recursively convert enum values and other non-YAML-safe types to primitives."""
    import enum

    if isinstance(obj, dict):
        return {k: _to_yaml_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_yaml_serializable(v) for v in obj]
    if isinstance(obj, enum.Enum):
        return obj.value
    return obj


# Written beside the checkpoints so the thesis exporter can report the config a
# run was trained with (launch overrides included) without an MLflow store.
EFFECTIVE_CONFIG_FILE = "effective_config.yaml"


def log_config_artifact(config) -> None:
    """Log effective runtime config as an MLflow artifact.

    Always serializes the in-memory config (including any CLI overrides) to
    ``config/effective_config.yaml``.  If the originating scenario YAML can be
    identified it is also logged to ``config/source_scenario.yaml`` for
    reference, but it never replaces the effective config.
    """
    import yaml

    from trading_rl.config import _derive_experiment_name

    # Log source YAML as reference only -- do not return early. Names are
    # derived exactly as the config loader derives experiment_name, which drops
    # the train/evaluate/experiment file stem: building the name from the full
    # path gave "<group>_<scenario>_train", which never matched. A scenario dir
    # can hold several YAMLs with the same derived name, so train.yaml, the one
    # that defines the run, is preferred.
    config_dir = Path("src/configs/scenarios")
    matches = [
        candidate
        for candidate in sorted(config_dir.rglob("*.yaml"))
        if _derive_experiment_name(candidate) == config.experiment_name
    ]
    if matches:
        source = next((m for m in matches if m.name == "train.yaml"), matches[0])
        mlflow.log_artifact(str(source), "config/source")

    # Always log the effective in-memory config (captures overrides).
    config_dict = _to_yaml_serializable(config.to_dict())

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, prefix="effective_config_"
    ) as f:
        yaml.safe_dump(config_dict, f, default_flow_style=False, sort_keys=False)
        mlflow.log_artifact(f.name, "config")
        os.unlink(f.name)

    log_dir = getattr(getattr(config, "logging", None), "log_dir", None)
    if log_dir:
        try:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            with (Path(log_dir) / EFFECTIVE_CONFIG_FILE).open("w") as f:
                yaml.safe_dump(
                    config_dict, f, default_flow_style=False, sort_keys=False
                )
        except OSError as exc:
            get_project_logger(__name__).warning(
                "could not write effective config log_dir={} error={}", log_dir, exc
            )


def _log_param_once(key: str, value) -> None:
    """log_param that tolerates a key already holding a different value.

    A resumed run re-logs every parameter into the run it continues; MLflow
    rejects a changed value (e.g. an extended training_max_steps), and one such
    rejection used to abort every parameter after it.
    """
    try:
        mlflow.log_param(key, value)
    except mlflow.exceptions.MlflowException as exc:
        if "already logged" not in str(exc):
            raise
        get_project_logger(__name__).debug(
            "param {} already logged with another value, kept", key
        )


def _code_git_commit() -> str:
    """Return the git commit of the running package, or ``"unknown"``.

    git is run in the package directory rather than the process cwd, so a run
    launched from outside the repository (MCP server, ``uv run --project``)
    still records the commit of the code that ran (#1941).
    """
    import shutil
    import subprocess

    git_bin = shutil.which("git") or "git"
    try:
        return (
            subprocess.check_output(  # noqa: S603 -- resolved git binary, fixed args
                [git_bin, "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parent,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def log_training_parameters(config) -> None:
    """Log core training parameters to MLflow."""
    from trading_rl.config import DEFAULT_INITIAL_PORTFOLIO_VALUE

    try:
        _log_param_once("experiment_name", str(config.experiment_name))
        _log_param_once("seed", int(config.seed))

        train_size = config.data.train_size
        _log_param_once(
            "data_train_size", "all" if train_size is None else int(train_size)
        )
        # The crypto DataConfig defaults (BTC/USDT, bitfinex2, 1m) only describe
        # runs that download data; log the symbols actually trained on (#1330).
        if config.data.download_data:
            _log_param_once("data_timeframe", str(config.data.timeframe))
            _log_param_once(
                "data_exchange_names", json.dumps(config.data.exchange_names)
            )
            _log_param_once("data_symbols", json.dumps(config.data.symbols))
        else:
            from trading_rl.data.preparation import symbol_from_path
            from trading_rl.pipeline.evaluation import _single_file_symbols

            if config.data.data_paths:
                # Filename prefix, as data preparation groups files (#1895).
                symbols = sorted({symbol_from_path(p) for p in config.data.data_paths})
            else:
                symbols = _single_file_symbols(config.data)
            _log_param_once("data_symbols", json.dumps(symbols))
        _log_param_once("data_download_data", bool(config.data.download_data))

        _log_param_once("env_name", str(config.env.name))
        _log_param_once("env_positions", json.dumps(config.env.positions))
        _log_param_once("env_trading_fees", float(config.env.trading_fees))
        _log_param_once(
            "env_borrow_interest_rate", float(config.env.borrow_interest_rate)
        )
        _log_param_once(
            "env_initial_portfolio_value",
            float(
                getattr(
                    config.env,
                    "initial_portfolio_value",
                    DEFAULT_INITIAL_PORTFOLIO_VALUE,
                )
            ),
        )

        _log_param_once(
            "network_actor_hidden_dims", json.dumps(config.network.actor_hidden_dims)
        )
        _log_param_once(
            "network_value_hidden_dims", json.dumps(config.network.value_hidden_dims)
        )

        _log_param_once("training_algorithm", str(config.training.algorithm))
        _log_param_once("training_actor_lr", float(config.training.actor_lr))
        _log_param_once("training_value_lr", float(config.training.value_lr))
        _log_param_once(
            "training_value_weight_decay", float(config.training.value_weight_decay)
        )
        _log_param_once("training_max_steps", int(config.training.max_steps))
        _log_param_once(
            "training_init_rand_steps", int(config.training.init_rand_steps)
        )
        _log_param_once(
            "training_frames_per_batch", int(config.training.frames_per_batch)
        )
        _log_param_once(
            "training_optim_steps_per_batch", int(config.training.optim_steps_per_batch)
        )
        _log_param_once("training_sample_size", int(config.training.sample_size))
        _log_param_once("training_buffer_size", int(config.training.buffer_size))
        _log_param_once(
            "training_checkpoint_interval",
            int(getattr(config.training, "checkpoint_interval", 0)),
        )
        _log_param_once("training_loss_function", str(config.training.loss_function))
        _log_param_once("eval_steps", int(config.evaluation.eval_steps))
        if config.evaluation.eval_fraction is not None:
            _log_param_once("eval_fraction", float(config.evaluation.eval_fraction))
        _log_param_once("training_eval_interval", int(config.training.eval_interval))
        _log_param_once("training_log_interval", int(config.training.log_interval))

        for attr in ("tau", "gamma"):
            if hasattr(config.training, attr):
                _log_param_once(
                    f"training_{attr}", float(getattr(config.training, attr))
                )
        # Algorithm settings live in nested configs (training.ppo.entropy_bonus,
        # training.td3.policy_noise, ...); looking them up flat logged none.
        import dataclasses

        for name in ("ppo", "td3", "sac", "linear"):
            sub = getattr(config.training, name, None)
            if sub is None or not dataclasses.is_dataclass(sub):
                continue
            for key, value in dataclasses.asdict(sub).items():
                if isinstance(value, bool | int | float | str) or value is None:
                    _log_param_once(f"training_{name}_{key}", value)

        _log_param_once("logging_log_dir", str(config.logging.log_dir))
        _log_param_once("logging_log_level", str(config.logging.log_level))

    except Exception as e:  # pragma: no cover - defensive
        get_project_logger(__name__).warning(
            f"Failed to log some training parameters: {e}"
        )


def log_parameter_faq_artifact() -> None:
    """Log parameter FAQ as both markdown and HTML artifacts."""
    logger = get_project_logger(__name__)

    try:
        if not mlflow.active_run():
            logger.warning("no active mlflow run skipping faq artifacts")
            return

        faq_path = Path(__file__).resolve().parent.parent / "docs" / "parameter_faq.md"
        if not faq_path.exists():
            logger.warning("faq file not found path={}", faq_path)
            return

        with open(faq_path, encoding="utf-8") as f:
            md_content = f.read()

        commit = _code_git_commit()
        short = commit[:8]
        if commit != "unknown":
            mlflow.set_tag("code_git_commit", commit)

        run_header = (
            f"<!-- generated -->\n"
            f"## Run Metadata\n\n"
            f"| Field | Value |\n"
            f"|---|---|\n"
            f"| Git commit | `{short}` (`{commit}`) |\n\n"
            f"---\n\n"
        )
        md_content = run_header + md_content

        try:
            # A fixed name, matching parameter_faq.html, so a resumed run
            # overwrites the file instead of adding a tmpXXXX.md copy (#1560).
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_md_path = os.path.join(tmp_dir, "parameter_faq.md")
                with open(tmp_md_path, "w", encoding="utf-8") as tmp_md:
                    tmp_md.write(md_content)
                mlflow.log_artifact(tmp_md_path, "documentation")
            logger.info("log faq markdown artifact commit={}", short)
        except Exception as md_error:
            logger.error("log faq markdown failed err={}", md_error)
            return

        try:
            import markdown

            try:
                html_content = markdown.markdown(
                    md_content, extensions=["tables", "fenced_code", "toc"]
                )
            except Exception as ext_error:
                logger.warning(
                    "markdown extensions failed trying basic conversion err={}",
                    ext_error,
                )
                html_content = markdown.markdown(md_content)

            styled_html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Parameter FAQ - Trading RL Experiments</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; line-height: 1.6; }}
        h1, h2, h3 {{ color: #333; }}
        h1 {{ border-bottom: 2px solid #eee; padding-bottom: 10px; }}
        h2 {{ border-bottom: 1px solid #eee; padding-bottom: 5px; margin-top: 30px; }}
        code {{ background: #f5f5f5; padding: 2px 4px; border-radius: 3px; font-family: 'Monaco', 'Consolas', monospace; }}
        pre {{ background: #f5f5f5; padding: 10px; border-radius: 5px; overflow-x: auto; }}
        ul, ol {{ padding-left: 20px; }}
        li {{ margin: 5px 0; }}
        strong {{ color: #2c3e50; }}
        blockquote {{ border-left: 4px solid #ddd; margin-left: 0; padding-left: 20px; color: #666; }}
        table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f5f5f5; }}
    </style>
</head>
<body>
{html_content}
</body>
</html>"""

            temp_dir = private_tmp_dir()
            html_temp_path = os.path.join(temp_dir, "parameter_faq.html")

            with open(html_temp_path, "w", encoding="utf-8") as f:
                f.write(styled_html)

            if os.path.exists(html_temp_path):
                mlflow.log_artifact(html_temp_path, "documentation")
                logger.info("log faq html artifact")
                os.unlink(html_temp_path)
            else:
                logger.error("html file was not created")

        except ImportError:
            logger.warning("markdown library not available skipping html conversion")
        except Exception as html_error:
            logger.error("log faq html failed err={}", html_error)

    except Exception as e:
        logger.error("faq artifact logging failed err={}", e)
