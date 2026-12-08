# CLI Reference

This section documents all command-line interface (CLI) tools for the trading RL project. The CLI is built with Typer and uses Rich for formatted output.

## Quick Start

```bash
# Run any command with uv
uv run python src/cli.py <command>

# Get help
uv run python src/cli.py --help
uv run python src/cli.py <command> --help
uv run python src/cli.py <subcommand> --help

# Enable verbose logging
uv run python src/cli.py --verbose <command>

# Override config parameters (OmegaConf dotlist)
uv run python src/cli.py train my_scenario --config-override training.max_steps=50000 --config-override env.batch_size=64
```

## Command Categories

| Category | Commands | Purpose |
|---|---|---|
| **Workflow** | `train`, `evaluate`, `data prepare`, `data generate`, `feature select`, `dashboard`, `result collect` | Core ML workflow: data, training, evaluation, experimentation |
| **Inspection & Validation** | `data preview`, `config list`, `config check`, `data check`, `guardrail check`, `scenario list` | Inspect datasets, configs, run guardrails, and data check quality |
| **MLflow Management** | `checkpoint`, `experiment`, `artifact` (each with `list` and `remove`), `run list`, `run status` | Manage MLflow experiments, runs, checkpoints, and artifacts |

## Category Links

- [Workflow Commands](./workflow_commands.md) - Core ML pipeline commands
- [Inspection & Validation](./inspection_validation.md) - Data inspection and validation
- [MLflow Management](./mlflow_management.md) - Experiment state management

## Global Options

| Option | Short | Description |
|---|---|---|
| `--verbose` | `-v` | Enable DEBUG level logging |
| `--log-regex <pattern>` | | Only show log lines matching this regex |

## Scenarios

Commands that need a scenario take it as an argument:
```bash
# Name under src/configs/scenarios/
uv run python src/cli.py train pooled/td3_h2_fees_0_dsr

# Path to a scenario directory or config file
uv run python src/cli.py train src/configs/scenarios/pooled/td3_h2_fees_0_dsr
```

## Config Overrides

Use `--config-override` with OmegaConf dotlist syntax (repeatable):
```bash
--config-override training.max_steps=50000 --config-override training.actor_lr=1e-4
```

## Naming Conventions

| What | Name |
|---|---|
| Commands | Singular noun, then verb: `checkpoint list`, `data check` |
| The thing to act on | An argument, not an option |
| Where to write / read | `--output` (`-o`) / `--input` |
| Print and also save a copy | `--export` |
| Whole days, end included | `--start-date`, `--end-date` |
| How many rows | `--limit` (`-n`) |
| Turn a step off | `--no-<step>` |
| Pass over items | `--skip-existing`, `--skip N` |
| Do not ask | `--yes` (`-y`); `--force` overrides a safety check |

Names used before December 2026 still work and print the new one. `-o` as a short form
of `--config-override` does too, and will go before `-o` can mean `--output` there. The
old names are listed in `src/cli/legacy.py`.

## Related Documentation

- [End-to-End Workflow Overview](../overview.md) - Full pipeline diagrams
- [Experiment Workflow](../experiment_workflow.md) - Detailed training workflow
- [Data Guide](../data_guide.md) - Data acquisition and generation
