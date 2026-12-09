# MLflow Management Commands

These commands manage MLflow experiments, runs, checkpoints, and artifacts. Use these to clean up resources, track progress, and organize your experimentation workflow.

## Table of Contents

- [checkpoint](#checkpoint)
- [experiment](#experiment)
- [artifact](#artifact)

---

## checkpoint

List checkpoints grouped by experiment with size, modification time, and step number. Supports deletion.

### Usage

```bash
uv run python src/cli.py checkpoint list
uv run python src/cli.py checkpoint list --log-dir <path>
```

### Options

| Option | Short | Default | Description |
|---|---|---|---|
| `--log-dir` | | `output/experiments` | Root directory to scan for checkpoints |
| `PATTERN` | | | `remove`: delete what matches this regex |
| `--all` | | `false` | `remove`: delete everything instead of a `PATTERN` |
| `--yes` | `-y` | `false` | `remove`: do not ask for confirmation |
| `--dry-run` | | `false` | `remove`: show what would be deleted |

### Output Columns

| Column | Description |
|---|---|
| experiment | Experiment name (derived from directory) |
| checkpoint | Checkpoint filename |
| size | File size (human-readable) |
| modified | Last modification time |
| step | Training step number (extracted from filename) |

### Examples

```bash
# List all checkpoints
uv run python src/cli.py checkpoint list

# Scan custom directory
uv run python src/cli.py checkpoint list --log-dir custom_logs

# Dry run deletion
uv run python src/cli.py checkpoint remove ".*_step_5000.pt$" --dry-run

# Delete old checkpoints (up to step 5000)
uv run python src/cli.py checkpoint remove ".*_step_[0-4]...\.pt$"

# Delete with confirmation
uv run python src/cli.py checkpoint remove "sine_wave.*"

# Force delete without confirmation
uv run python src/cli.py checkpoint remove --all --yes
```

---

## experiment

List available MLflow experiments or permanently delete them. Supports soft-delete and purging.

### Usage

```bash
uv run python src/cli.py experiment list
uv run python src/cli.py experiment list --tracking-uri <uri>
```

### Options

| Option | Short | Default | Description |
|---|---|---|---|
| `--tracking-uri` | | `sqlite:///mlflow.db` | MLflow tracking URI |
| `PATTERN` | | | `remove`: delete what matches this regex |
| `--all` | | `false` | `remove`: delete everything instead of a `PATTERN` |
| `--yes` | `-y` | `false` | `remove`: do not ask for confirmation |
| `--dry-run` | | `false` | `remove`: show what would be deleted |

### Output Columns

| Column | Description |
|---|---|
| experiment_id | MLflow experiment ID |
| name | Experiment name |
| lifecycle_stage | active or deleted |
| creation_time | When experiment was created |
| runs | Number of runs in experiment |

### Remove vs Prune

- **Delete**: Experiments are marked as deleted (`lifecycle_stage = deleted`) but remain in the database
- **Purge**: Permanently removes soft-deleted experiments from the SQLite database (`experiment prune`, requires a `sqlite:///` tracking URI)

### Examples

```bash
# List all experiments
uv run python src/cli.py experiment list

# List experiments from remote server
uv run python src/cli.py experiment list --tracking-uri http://localhost:5000

# Dry run deletion
uv run python src/cli.py experiment remove "sine_wave" --dry-run

# Delete experiments matching pattern
uv run python src/cli.py experiment remove "pooled.*"

# Purge soft-deleted experiments
uv run python src/cli.py experiment prune --yes

# Delete all experiments (dangerous)
uv run python src/cli.py experiment remove --all
```

---

## artifact

List MLflow artifacts grouped by experiment and run. Supports filtering and deletion.

### Usage

```bash
uv run python src/cli.py artifact list
uv run python src/cli.py artifact list --tracking-uri <uri>
```

### Options

| Option | Short | Default | Description |
|---|---|---|---|
| `--tracking-uri` | | `sqlite:///mlflow.db` | MLflow tracking URI |
| `--experiment` | | | Filter experiments by regex |
| `RUN_ID` | | | `list`: only this run; with `remove`, use `--run-id` |
| `--prefix` | | | Only list artifacts under this path prefix |
| `PATTERN` | | | `remove`: delete what matches this regex |
| `--all` | | `false` | `remove`: delete everything instead of a `PATTERN` |
| `--yes` | `-y` | `false` | `remove`: do not ask for confirmation |
| `--dry-run` | | `false` | `remove`: show what would be deleted |
| `--limit` | `-n` | `50` | Maximum runs to show per experiment |

### Output Structure

Artifacts are displayed grouped by experiment and run:
```
<experiment_name> (id: <exp_id>)
  <run_name> (id: <run_id>)
    <artifact_path> (<size>)
```

### Common Artifacts

| Artifact Type | Path | Description |
|---|---|---|
| Checkpoints | `checkpoints/*.pt` | Model weights |
| Plots | `plots/*.png` | Evaluation plots |
| Results | `results.json` | Evaluation metrics |
| Configs | `config.yaml` | Training configuration |

### Examples

```bash
# List all artifacts
uv run python src/cli.py artifact list

# Filter by experiment
uv run python src/cli.py artifact list --experiment "sine_wave"

# List specific run
uv run python src/cli.py artifact list 1234567890abcdef

# Filter by path prefix
uv run python src/cli.py artifact list --prefix "checkpoints"

# Delete plots
uv run python src/cli.py artifact remove ".*\.png$"

# Dry run deletion
uv run python src/cli.py artifact remove ".*checkpoint.*" --dry-run

# Use remote MLflow
uv run python src/cli.py artifact list --tracking-uri http://localhost:5000
```

---

## Common Workflows

### Clean Up Old Experiments

```bash
# 1. List experiments to identify old ones
uv run python src/cli.py experiment list

# 2. Dry run deletion to verify
uv run python src/cli.py experiment remove "old_experiment_.*" --dry-run

# 3. Delete confirmed
uv run python src/cli.py experiment remove "old_experiment_.*" --yes

# 4. Purge soft-deleted from DB
uv run python src/cli.py experiment prune --yes
```

### Find and Remove Large Artifacts

```bash
# 1. List all artifacts to find large ones
uv run python src/cli.py artifact list

# 2. Delete specific large artifacts
uv run python src/cli.py artifact remove --run-id 1234567890abcdef --all

# 3. Or delete by pattern
uv run python src/cli.py artifact remove ".*\.pt$"
```

### Checkpoint Management

```bash
# 1. List checkpoints with sizes
uv run python src/cli.py checkpoint list

# 2. Delete early checkpoints (keep only recent)
uv run python src/cli.py checkpoint remove ".*_step_[0-4]...\.pt$" --dry-run
uv run python src/cli.py checkpoint remove ".*_step_[0-4]...\.pt$" --yes
```

## Related Commands

- [Inspection & Validation](./inspection_validation.md) - Data inspection commands
- [Workflow Commands](./workflow_commands.md) - Core ML pipeline commands
- [CLI Overview](./overview.md) - CLI reference overview
