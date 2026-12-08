# Inspection & Validation Commands

These commands help you inspect datasets, list configurations, and data check quality before training.

## Table of Contents

- [data preview](#data-preview)
- [config list](#config-list)
- [config check](#config-check)
- [data check](#data-check)
- [guardrail check](#guardrail-check)
- [scenario](#scenario)

---

## data preview

Show a summary of the prepared dataset for a scenario. Displays split sizes, date ranges, per-feature statistics, correlations, and raw file inventory.

### Usage

```bash
uv run python src/cli.py data preview <name>
uv run python src/cli.py data preview <path>
```

### Options

| Option | Short | Default | Description |
|---|---|---|---|
| `SCENARIO` | | | Scenario name or path under `src/configs/scenarios` |
| `--config-override` | | | OmegaConf dotlist override (repeatable) |
| `--limit` | `-n` | `20` | Max feature rows to show in stats table |
| `--skip` | `0` | | Skip first N rows before computing feature stats (excludes indicator warm-up) |
| `--corr` | | `false` | Show feature-reward correlation table (Pearson + Spearman) |
| `--export` | | `false` | Export tables as CSV files to `reports/peek/<scenario>/` |

### Output Sections

1. **Splits Table**: train/val/test sizes, column counts, timestamps, time deltas
2. **Feature Statistics**: mean, std, min, max, nulls per feature (with selection status)
3. **Price Log-Returns**: distribution stats for the price series (always-long proxy)
4. **Feature Correlations** (optional): Pearson and Spearman correlation vs log-returns
5. **Raw File Inventory**: events and trades per symbol per split, time delta stats

### Examples

```bash
# Basic peek at a scenario
uv run python src/cli.py data preview pooled/td3_hft_lob_state_space_pooled_streaming_selected

# Show all features
uv run python src/cli.py data preview td3_hft_lob --limit 100

# Show correlations
uv run python src/cli.py data preview sine_wave/ppo_no_trend --corr

# Export to CSV
uv run python src/cli.py data preview sine_wave/ppo_no_trend --export

# Skip warmup rows manually
uv run python src/cli.py data preview td3_hft_lob --skip 100

# Override config parameters
uv run python src/cli.py data preview sine_wave/ppo_no_trend --config-override data.train_size=10000
```

### Warmup Detection

The command automatically detects warmup requirements from the feature config (maximum `window`, `period`, `rolling_window` values). Use `--skip` to override.

### Exported Files (with `--export`)

```
reports/peek/<scenario>/
  splits.json
  raw_file_inventory.json
  feature_stats.csv
  log_return_stats.csv
  correlations.csv
```

---

## config list

List config YAML files sorted by most recently modified. Shows algorithm, reward type, and other key fields.

### Usage

```bash
uv run python src/cli.py config list
```

### Options

| Option | Short | Default | Description |
|---|---|---|---|
| `--limit` | `-n` | `20` | Number of configs to show |
| `--dir` | `-d` | `src/configs` | Directory to search |
| `--filter` | | | Filter by substring in path |

### Output Columns

| Column | Description |
|---|---|
| modified | Last modification time |
| scenario | Scenario label (stripped of leading `scenarios/`) |
| algorithm | Training algorithm (PPO, DDPG, TD3) |
| reward | Reward type from env config |
| backend | Environment backend (torchrl, gymnasium) |

### Examples

```bash
# Show recent configs
uv run python src/cli.py config list

# Filter to TD3 scenarios
uv run python src/cli.py config list --filter td3

# Show more results
uv run python src/cli.py config list --limit 50

# Search specific directory
uv run python src/cli.py config list --dir src/configs/scenarios/pooled
```

---

## config check

Validate experiment config, data dependencies, and feature wiring. Checks that:
- Config file loads correctly
- Data paths exist
- Feature config is valid
- Required parameters are present

### Usage

```bash
uv run python src/cli.py config check <name>
uv run python src/cli.py config check <path>
```

### Options

| Option | Short | Description |
|---|---|---|
| `SCENARIO` | | Scenario name or path to scenario file |
| `--config-override` | | OmegaConf override in dotlist format |

### Examples

```bash
# Validate a scenario
uv run python src/cli.py config check sine_wave/ppo_no_trend

# Validate a specific config file
uv run python src/cli.py config check src/configs/scenarios/pooled/td3_hft_lob.yaml
```

---

## data check

Validate the prepared dataset for a scenario using DataValidator. Checks data quality issues including NaNs, infinities, duplicates, zero variance, LOB deltas, temporal ordering, and data leakage.

### Usage

```bash
uv run python src/cli.py data check <name>
uv run python src/cli.py data check <path>
```

### Options

| Option | Short | Default | Description |
|---|---|---|---|
| `SCENARIO` | | | Scenario name or path |
| `--config-override` | | | OmegaConf override |
| `--no-nan-check` | | `false` | Skip NaN check |
| `--no-inf-check` | | `false` | Skip infinity check |
| `--no-duplicate-check` | | `false` | Skip duplicate index check |
| `--no-zero-variance-check` | | `false` | Skip zero-variance feature check |
| `--no-lob-delta-check` | | `false` | Skip LOB delta check |
| `--no-temporal-order-check` | | `false` | Skip temporal ordering check |
| `--no-overlap-check` | | `false` | Skip index overlap / data-leakage check |
| `--no-size-check` | | `false` | Skip split-size vs config check |
| `--lob-levels` | | `5` | Number of LOB levels to check for deltas |
| `--details` | | `false` | Show description for each check |
| `--transpose` | `-t` | `false` | Transpose data glimpse table (shows all columns) |

### Checks Performed

| Check | Description |
|---|---|
| NaN check | Ensures no missing values in feature columns |
| Infinity check | Ensures no infinite values |
| Duplicates check | Ensures no duplicate timestamps in index |
| Zero variance | Flags features with zero or near-zero variance |
| LOB deltas | Validates LOB price/size levels change correctly |
| Temporal order | Ensures timestamps are monotonically increasing |
| Overlap | Ensures no data leakage between train/val/test splits |
| Sizes | Validates split sizes match config expectations |

### Examples

```bash
# Full validation
uv run python src/cli.py data check pooled/td3_hft_lob

# Skip specific checks
uv run python src/cli.py data check sine_wave/ppo_no_trend --no-lob-delta-check --no-overlap-check

# With a description of each check
uv run python src/cli.py data check td3_hft_lob --details

# Show all columns in glimpse
uv run python src/cli.py data check sine_wave/ppo_no_trend --transpose
```

---

## guardrail check

Run pre-flight config guardrails (parameter consistency checks). Checks training parameter relationships like sample_size vs buffer_size, sample_size vs init_rand_steps, and algorithm-specific constraints. Reports FATAL and WARN findings without running training.

### Usage

```bash
uv run python src/cli.py guardrail check <name>
uv run python src/cli.py guardrail check <path>
```

### Options

| Option | Short | Description |
|---|---|---|
| `SCENARIO` | | Scenario name or path to scenario file |
| `--config-override` | | OmegaConf override in dotlist format (repeatable) |

### Checks Performed

| Check | Severity | Description |
|---|---|---|
| `sample_size > init_rand_steps` | FATAL | Off-policy algorithms crash if buffer has insufficient data on first sample |
| `sample_size > buffer_size` | FATAL | Buffer can never hold a full mini-batch |
| `sample_size > frames_per_batch` | FATAL (PPO) | PPO mini-batch larger than rollout |
| `init_rand_steps vs buffer_size` | WARN | Early gradient updates draw from tiny, correlated pool |
| `warmup_rows vs train_size` | WARN | Discards too much of training set |
| `checkpoint_interval vs max_steps` | WARN | No checkpoints — crash loses all progress |
| `seed` | WARN | Run not reproducible without fixed seed |
| `positions` | WARN | Neutral position missing — agent always invested |

### Exit Codes

- `0` — Guardrails passed (no findings)
- `1` — Fatal errors found (training would fail)

### Examples

```bash
# Run guardrails on a scenario
uv run python src/cli.py guardrail check sine_wave/td3_no_trend

# Use a specific config file
uv run python src/cli.py guardrail check src/configs/scenarios/pooled/td3_hft_lob.yaml

# Override config parameters before checking
uv run python src/cli.py guardrail check sine_wave/td3_no_trend --config-override training.sample_size=256
```

---

## scenario

List available scenario configurations. Supports deletion with confirmation.

### Usage

```bash
uv run python src/cli.py scenario list
```

### Options

| Option | Short | Default | Description |
|---|---|---|---|
| `PATTERN` | | | `remove`: delete what matches this regex |
| `--all` | | `false` | `remove`: delete everything instead of a `PATTERN` |
| `--yes` | `-y` | `false` | `remove`: do not ask for confirmation |
| `--dry-run` | | `false` | `remove`: show what would be deleted |

### Examples

```bash
# List all scenarios
uv run python src/cli.py scenario list

# Dry run deletion
uv run python src/cli.py scenario remove "sine_wave" --dry-run

# Delete with confirmation
uv run python src/cli.py scenario remove "sine_wave"

# Force delete without confirmation
uv run python src/cli.py scenario remove --all --yes
```

## Related Commands

- [Workflow Commands](./workflow_commands.md) - Core ML pipeline commands
- [MLflow Management](./mlflow_management.md) - Experiment state management
- [CLI Overview](./overview.md) - CLI reference overview
