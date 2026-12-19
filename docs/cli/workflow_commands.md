# Workflow Commands

These commands form the core ML pipeline: data generation, feature research, training, evaluation, and result aggregation.

## Table of Contents

- [train](#train)
- [evaluate](#evaluate)
- [data prepare](#data-prepare)
- [data generate](#data-generate)
- [feature select](#feature-select)
- [dashboard](#dashboard)
- [result collect](#result-collect)

---

## train

Train trading agents (single run or multiple trials). Supports checkpoint resumption and multi-trial experiments. Pre-flight guardrails run automatically before training.

### Pre-flight Guardrails

Guardrails check config parameter consistency and report issues:
- `sample_size` vs `buffer_size`, `init_rand_steps`, `frames_per_batch`
- Algorithm-specific constraints (PPO, TD3, DDPG)
- Reproducibility (seed), checkpointing, positions configuration

To run guardrails without training:
```bash
uv run python src/cli.py guardrail check <name>
```

See [Inspection & Validation](./inspection_validation.md#guardrail-check) for details.

### Usage

```bash
# Basic training
uv run python src/cli.py train <name>

# Multiple trials
uv run python src/cli.py train <name> --trials 5
```

### Options

| Option | Short | Default | Description |
|---|---|---|---|
| `--trials` | `-t` | `1` | Number of trials to run (1 = single run) |
| `--name` | | | MLflow experiment name (defaults to config's experiment_name) |
| `SCENARIO` | | | Path to custom config file |
| `--config-override` | | | OmegaConf override in dotlist format (repeatable) |
| `--clear-cache` | | `false` | Clear cached datasets and models before running |
| `--from-checkpoint` | | | Path to checkpoint file to resume from |
| `--from-last-checkpoint` | | `false` | Resume from the most recent checkpoint for the experiment |
| `--additional-steps` | | | Additional steps to train when resuming |
| `--interactive` | `-i` | `false` | Ask setup questions before training starts |

### Checkpoint Resume

Checkpoint options are only supported for single-run training (`--trials 1`).

| Mode | Description |
|---|---|
| `--from-last-checkpoint` | Auto-finds the most recent checkpoint in the experiment directory |
| `--from-checkpoint <path>` | Use a specific checkpoint file |
| `--additional-steps N` | Train for N additional steps from the checkpoint |

### Examples

```bash
# Basic training with scenario
uv run python src/cli.py train sine_wave/ppo_no_trend

# With custom config (full path or group/name shorthand)
uv run python src/cli.py train src/configs/scenarios/sine_wave/ppo_no_trend.yaml
uv run python src/cli.py train sine_wave/ppo_no_trend

# Override config parameters
uv run python src/cli.py train sine_wave/ppo_no_trend --config-override training.max_steps=10000

# Custom experiment name
uv run python src/cli.py train sine_wave/ppo_no_trend --name my_experiment

# Multiple trials (hyperparameter sweep)
uv run python src/cli.py train sine_wave/ppo_no_trend --trials 5

# Resume from last checkpoint
uv run python src/cli.py train sine_wave/ppo_no_trend --from-last-checkpoint --additional-steps 5000

# Resume from specific checkpoint
uv run python src/cli.py train --from-checkpoint logs/my_exp/my_exp_checkpoint_step_1000.pt --additional-steps 10000

# Verbose logging
uv run python src/cli.py --verbose train sine_wave/ppo_no_trend

# Interactive setup
uv run python src/cli.py train --interactive
uv run python src/cli.py train sine_wave/ppo_no_trend --interactive
```

---

## evaluate

Evaluate a trained policy from a checkpoint without re-running training.

### Usage

```bash
# Evaluate the latest checkpoint on val and test splits (default)
uv run python src/cli.py evaluate <scenario>

# Evaluate only one split
uv run python src/cli.py evaluate <scenario> --split test
```

### Options

| Option | Short | Default | Description |
|---|---|---|---|
| `SCENARIO` | | | Path or scenario shorthand for the experiment config YAML |
| `--checkpoint` | | | Path to a .pt checkpoint file (auto-discovered if omitted) |
| `--split` | `-s` | `all` | Data split(s) to evaluate: train, val, test, or all |
| `--only` | | | Components to run (repeatable): metrics, benchmarks, plots, stats |
| `--output` | | `./eval_results` | Directory to write results.json and plot PNGs |
| `--config-override` | | | OmegaConf dotlist override (repeatable) |
| `--tracking-uri` | | `sqlite:///mlflow.db` | MLflow tracking URI |
| `--no-mlflow` | | `false` | Skip MLflow logging (results only to `--output`) |
| `--input` | | | Path to an arbitrary raw parquet file to evaluate on |
| `--save-rollout` | | `false` | Save per-step rollout data to <output>/<split>_rollout.csv |

### Splits

- `train` - Evaluate on training data (for in-sample analysis)
- `val` - Evaluate on validation data (for model selection)
- `test` - Evaluate on test data (for final evaluation)
- `all` - Evaluate on all three splits (default)

### Components

| Component | Description |
|---|---|
| `metrics` | Compute Sharpe, total return, max drawdown, win rate, etc. |
| `benchmarks` | Compare vs buy-and-hold, TWAP, VWAP |
| `plots` | Generate wealth curves, action distributions, etc. |
| `stats` | Run statistical significance tests |

### Output Files

```
<output>/
  results.json           # All metrics and statistics
  wealth_curve.png       # Cumulative return over time
  action_dist.png        # Action distribution histogram
  <split>_rollout.csv    # Per-step rollout data (if --save-rollout)
```

### Examples

```bash
# Evaluate the latest checkpoint on val and test splits
uv run python src/cli.py evaluate sine_wave/ppo_no_trend

# Evaluate only one split
uv run python src/cli.py evaluate sine_wave/ppo_no_trend --split test

# Only compute metrics and plots, skip benchmarks and stats
uv run python src/cli.py evaluate sine_wave/ppo_no_trend --only metrics --only plots

# Use a specific checkpoint
uv run python src/cli.py evaluate sine_wave/ppo_no_trend \
    --checkpoint logs/my_exp/my_exp_checkpoint_step_5000.pt

# Skip MLflow, write results locally only
uv run python src/cli.py evaluate sine_wave/ppo_no_trend --no-mlflow

# Use a remote MLflow server
uv run python src/cli.py evaluate sine_wave/ppo_no_trend \
    --tracking-uri http://localhost:5000

# Evaluate on an arbitrary parquet file (feature pipeline applied automatically)
uv run python src/cli.py evaluate pooled/td3_hft_lob_state_space_pooled_streaming_selected \
    --checkpoint logs/my_exp/checkpoint.pt \
    --input data/raw/stocks/daily/AAPL/AAPL_2026-03-10_raw_mbp-10_us_hours.parquet \
    --no-mlflow

# Save rollout for offline analysis
uv run python src/cli.py evaluate sine_wave/ppo_no_trend --save-rollout
```

---

## data prepare

Materialise features and populate the data cache without training. Run this once after changing feature configs so subsequent feature select and train runs hit the cache immediately.

### Usage

```bash
uv run python src/cli.py data prepare <name>
```

### Options

| Option | Short | Description |
|---|---|---|
| `SCENARIO` | | Scenario name or path under `src/configs/scenarios` |
| `--config-override` | | OmegaConf dotlist override (repeatable) |

### Pipeline Steps

1. **Load raw data** - Read parquet files from `data_paths`
2. **Chronological split** - Split per symbol into train/val/test
3. **Feature pipeline fit** - Fit feature transformations on train data only
4. **Feature transform** - Transform all splits
5. **Cache write** - Write to parquet cache and memmap files

### Cache Locations

```
data/prepared/        # Parquet cache
data/memmap/          # Memmap files per symbol
  {symbol}_train_data.npy
  {symbol}_val_data.npy
  {symbol}_test_data.npy
```

### Examples

```bash
# Prepare data for a scenario
uv run python src/cli.py data prepare sine_wave/ppo_no_trend

# Use specific config file
uv run python src/cli.py data prepare src/configs/scenarios/pooled/td3_hft_lob.yaml

# Override config parameters
uv run python src/cli.py data prepare sine_wave/ppo_no_trend --config-override data.train_size=50000
```

---

## data generate

Generate synthetic price data from existing parquet files. Supports sine wave patterns and upward drift patterns.

### Usage

```bash
uv run python src/cli.py data generate [SCENARIO] [options]
uv run python src/cli.py data list [--input DIR]
uv run python src/cli.py data copy --input FILE [--output PATH]
```

### Main Options

| Option | Short | Description |
|---|---|---|
| `SCENARIO` | | Generator config, or training scenario whose `data.data_config` names one (output goes to its `data.data_path`) |
| `--kind` | | Pattern to generate: `sine-wave` or `upward-drift` |
| `--input` | | Parquet file to sample from |
| `--output` | `-o` | File (`*.parquet`) or directory to write to |
| `--start-date` | | First day to keep (YYYY-MM-DD) |
| `--end-date` | | Last day to keep, included (YYYY-MM-DD) |
| `--sample-size` | | Number of rows to sample randomly |

### Sine Wave Options

| Option | Description |
|---|---|
| `--n-periods` | Number of sine wave periods |
| `--samples-per-period` | Samples per sine wave period |
| `--base-price` | Base price level |
| `--amplitude` | Sine wave amplitude |
| `--trend-slope` | Linear trend slope per step |
| `--volatility` | Random noise factor |

### Upward Drift Options

| Option | Description |
|---|---|
| `--drift-samples` | Number of samples for drift pattern |
| `--drift-rate` | Exponential drift rate per step |
| `--drift-volatility` | Volatility factor for drift pattern |
| `--drift-floor` | Pullback floor multiplier for drift pattern |

### Examples

```bash
# Generate a training scenario's data from its data.data_config
uv run python src/cli.py data generate sine_wave/td3_no_trend

# Generate sine wave pattern
uv run python src/cli.py data generate --kind sine-wave \
    --n-periods 10 \
    --samples-per-period 100 \
    --base-price 100 \
    --amplitude 10

# Generate upward drift pattern
uv run python src/cli.py data generate --kind upward-drift \
    --drift-samples 10000 \
    --drift-rate 0.0001

# Sample from existing file
uv run python src/cli.py data generate \
    --input data/raw/stocks/AAPL_2024-01-01_raw_mbp-10.parquet \
    --sample-size 1000

# Copy file without modifications
uv run python src/cli.py data copy \
    --input data/raw/original.parquet \
    --output data/raw/synthetic/copy.parquet

# List available files
uv run python src/cli.py data list
```

---

## feature select

Run offline feature scoring and shortlist generation. Computes information coefficient (IC) and information coefficient information ratio (ICIR) per feature across multiple horizons.

### Usage

```bash
uv run python src/cli.py feature select --config <file>
```

### Options

| Option | Description |
|---|---|
| `SCENARIO` | Scenario name or path to derive research settings from |
| `--config` | Feature research config YAML, instead of a `SCENARIO` |
| `--config-override` | OmegaConf override in dotlist format |

### Research Process

1. **Split data** - Chronological split for IC scoring
2. **Fit pipeline** - Feature pipeline fit on train, transform both splits
3. **Compute IC/ICIR** - Rolling Spearman rank correlation vs Sharpe-proxy target
4. **Aggregate** - Mean ICIR ranking across symbols
5. **Select** - Greedy conditional IC selection with linear residualisation for redundancy
6. **Export** - Write `selected_features.yaml` reduced feature config

### Output

```
reports/feature_research/<scenario>/
  feature_scores.json     # IC/ICIR per feature per horizon
  feature_rankings.json   # Aggregate rankings
  selected_features.yaml  # Reduced feature config
```

### Examples

```bash
# Use feature research config
uv run python src/cli.py feature select \
    --config src/configs/feature_research/pooled_hft_lob.yaml

# Derive from experiment scenario
uv run python src/cli.py feature select \
    pooled/td3_hft_lob_state_space_pooled_streaming_selected
```

---

## dashboard

Launch MLflow UI for viewing experiments, runs, metrics, and artifacts.

### Usage

```bash
uv run python src/cli.py dashboard
```

### Options

| Option | Short | Default | Description |
|---|---|---|---|
| `--port` | `-p` | `5000` | Port for MLflow UI |
| `--host` | | `localhost` | Host for MLflow UI |
| `--tracking-uri` | | | MLflow tracking URI (default sqlite:///mlflow.db) |

### Examples

```bash
# Default MLflow UI
uv run python src/cli.py dashboard

# Custom port
uv run python src/cli.py dashboard --port 8080

# Remote MLflow server
uv run python src/cli.py dashboard --tracking-uri http://localhost:5000

# Expose to network
uv run python src/cli.py dashboard --host 0.0.0.0 --port 5000
```

### UI Features

- Experiment comparison
- Run metrics and parameters
- Artifact visualization
- Parallel coordinates plots
- Hyperparameter optimization tracking

---

## result collect

Merge per-algorithm evaluation results into a single thesis results directory.

### Usage

```bash
uv run python src/cli.py result collect \
    --algorithm TD3 --dir ./eval_results/td3 \
    --algorithm DDPG --dir ./eval_results/ddpg \
    --algorithm PPO --dir ./eval_results/ppo \
    --output masters_thesis_results/
```

### Options

| Option | Short | Default | Description |
|---|---|---|---|
| `--algorithm` | `-a` | | Algorithm name (repeat for each) |
| `--dir` | `-d` | | Path to eval_results directory for the algorithm |
| `--output` | `-o` | `masters_thesis_results` | Destination directory for aggregated results |
| `--overwrite` | | `false` | Overwrite existing output |

### Output Structure

```
<output>/
  <algorithm_1>/
    results.json
    plots/
      wealth_curve.png
      action_dist.png
  <algorithm_2>/
    ...
  aggregated_results.json
```

### Examples

```bash
# Collect results from multiple algorithms
uv run python src/cli.py result collect \
    -a TD3 -d ./eval_results/td3 \
    -a DDPG -d ./eval_results/ddpg \
    -a PPO -d ./eval_results/ppo

# Custom output directory
uv run python src/cli.py result collect \
    -a TD3 -d ./eval_results/td3 \
    -o my_thesis_results/

# Overwrite existing
uv run python src/cli.py result collect \
    -a TD3 -d ./eval_results/td3 \
    --overwrite
```

## Related Commands

- [Inspection & Validation](./inspection_validation.md) - Data inspection commands
- [MLflow Management](./mlflow_management.md) - Experiment state management
- [CLI Overview](./overview.md) - CLI reference overview
