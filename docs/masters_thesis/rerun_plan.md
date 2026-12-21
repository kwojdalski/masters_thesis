# Re-run Scoping Plan: #859, #1259, #1390

Purpose: list exactly what must be re-run for the three issues that need new experiment output, the
commands to run, where the output lands, how it reaches `thesis/qmd/results/`, which thesis passages
change, and what it costs. Nothing here has been run: this checkout has no GPU, no raw LOB data
(`data/raw` is empty) and no `output/experiments/<pooled scenario>` directories, so the saved
checkpoints and rollouts the plan relies on are on the machine that produced the September runs.
Every fact below cites the code that establishes it.

## Facts the plan rests on

- **CPU only.** `device` must be `"cpu"`, and validation rejects anything else
  (`src/trading_rl/config.py:704-710`, `:1248`). The cost is CPU process-hours, not GPU-hours.
- **Seed key.** Top-level `seed` (`src/trading_rl/config.py:1247`). Every pooled scenario sets
  `seed: 42` (e.g.
  `src/configs/scenarios/pooled/td3_hft_lob_state_space_pooled_streaming_selected_dsr/train.yaml:1`).
  Override with `--config-override seed=N`. `set_seed` seeds python, numpy and torch
  (`src/trading_rl/pipeline/training.py:101-117`).
- **Multi-seed sweeps already exist.** `cli.py train <scenario> --trials N` (`src/cli.py:497-499`,
  `:596-609`) calls `run_multiple_experiments` (`src/trading_rl/train_trading_agent.py:148`). Trial
  seeds are `seed + trial_number` (`:242`). Each trial writes to `<logging.log_dir>/seed_<N>/`
  (`:258-262`). A `seed_sweep.json` manifest in `logging.log_dir` lists the seeds of the latest
  sweep (`:248-252`).
- **Aggregation.** `results_io.load_run_entry` averages `seed_*/results.json` of the latest sweep,
  using the manifest to drop stale seeds (`src/trading_rl/evaluation/results_io.py:31-46`,
  `:196-226`, `:246-257`). It returns a **mean only**. `h1_performance_report.py:59` and
  `sensitivity_report.py:40` use it. Only `h3_feature_sensitivity_report.py:71-99` also reports a
  std across seeds.
- **The exporter handles seed sweeps (gap closed).** Pointed at a sweep directory
  (`--input output/experiments/$N`), `scripts/export_eval_to_thesis.py` exports the latest sweep's
  `seed_*/results.json` (manifest-filtered, as `results_io` does). The usual snapshot fields come
  from the lowest seed (the reference seed, so plots, benchmarks and Table 5 stay one rollout).
  `evaluation_report.json` gains `__seed_distribution__`: per-seed values and, per metric, `n`,
  mean, sample std, min, max and a 95% t-interval. `run.json` gains `seed_sweep`. Both appear only
  when there are two or more seeds, so single-run snapshots are unchanged. Seeds on a different
  split or symbol set are refused. Table 4 and `build_comparison_rows` (`thesis_tables.fmt_metric`)
  render `mean (std)` with "(N seeds)" in the row label. The prose macros still read the
  top-level (reference seed) fields.
- **Pipeline.** `uv run thesis-experiments <h1..h5|h5e|all>` (entry point `pyproject.toml:88`) runs
  guardrails, train, evaluate, report and export (`src/masters_thesis/experiments.py:691-751`).
  Train output goes to `<output_root>/<scenario name without "pooled/">` (`:544-559`). Evaluate adds
  `--per-symbol --save-rollout` (`:594-630`). The components per hypothesis are in `_EVAL_ONLY`
  (`:181-198`). `export_to_thesis: false` in `src/configs/experiment_sets/full.yaml:12`, so export
  is **manual**: `uv run python scripts/export_eval_to_thesis.py <scenario> --input <dir>
  --experiment-name pooled_<name>` (the same call as `_export_all`, `experiments.py:656-688`).
  Thesis prose macros are regenerated from the snapshots at pre-render
  (`scripts/generate_thesis_value_macros.py:1-23`).
- **Budgets of the published snapshots.** H1 TD3, DDPG and PPO trained for 3,000,000 steps
  (`thesis/qmd/results/pooled_{td3,ddpg,ppo}_hft_lob_state_space_pooled_streaming_selected_dsr/latest_finished/hyperparams.json`,
  `trained_steps`). Random trained for 2,000 steps (`max_steps: 2000`, `trained_steps: null`). Every
  H2-H5 snapshot has `trained_steps: 500000`, and H2-H4 were scored with
  `evaluation.eval_fraction=0.1` (`full.yaml:21-28`). The scenario YAMLs default to 3,000,000 steps
  and `eval_fraction: 1.0` (`train.yaml:77`, `:98`).
- **Instruments do not multiply training.** One pooled agent is trained on all six symbols
  (`train.yaml:3-28`). A single `evaluate --per-symbol` call scores each symbol separately into
  `<output>/per_symbol/<SYM>/` (`src/cli/commands/evaluate_command.py:394-399`). The test windows
  are AAPL 969,218 steps, AMZN 1,128,425, AVGO 219,691, META 136,676, MSFT 380,317 and TSLA 839,106,
  3,673,433 in total (the `n_steps` fields in the H1 `run.json` files). AAPL is 26.4% of that.
- **No wall times are recorded.** Every `run.json` snapshot has `start_time: null`. No artifact
  records a training duration or throughput. Only evaluation end times exist. The H1 evaluations ran
  in order (`_evaluate_all`, sequential unless `--parallel`), and their end times are DDPG 07:22,
  PPO 10:11 and Random 12:26 UTC on 2026-09-01. **Inference, not measured:** one H1 evaluation
  (val+test, six symbols, metrics, benchmarks, plots and stats with 10,000 bootstrap samples) takes
  about 2.2-2.8 h.

## #859: headline configurations with at least 10 seeds

**Done on 2026-12-21.** TD3, DDPG, PPO and Random were each trained and evaluated with seeds 42-51
at the full budget, exported, and the thesis prose updated. Ten-seed mean return (std): TD3 307.2%
(7.3), DDPG 310.2% (4.6), PPO 213.1% (35.0), Random -0.01% (0.13). Measured costs on this machine:
one 3M-step seed trains in 67-90 min (TD3 and DDPG about 75, PPO about 87), and one per-symbol test
evaluation without significance tests takes 27-55 min. The steps below are kept for reference.

**Headline configs** (`experiments.py:65-71`, snapshot dirs `thesis/qmd/results/pooled_<name>`):
`pooled/{td3,ddpg,ppo,random}_hft_lob_state_space_pooled_streaming_selected_dsr`. Linear
(`pooled/linear_...`) is a fitted forecast, not an RL learner (`06-00-results.qmd:53-60`), and is
not among the reviewer's four algorithms.

**Train** (one sweep per algorithm. Seeds are 42..51, so the published seed is included. A separate
MLflow file per process avoids SQLite write conflicts, as
`scripts/train_all_thesis_experiments.sh:84-88` does):

```bash
A=td3   # then random, ddpg, ppo
N=${A}_hft_lob_state_space_pooled_streaming_selected_dsr
uv run python src/cli.py train pooled/$N --trials 10 \
  --config-override seed=42 \
  --config-override logging.log_dir=output/experiments/$N \
  --config-override training.skip_guardrail_prompts=true \
  --config-override tracking.tracking_uri=sqlite:///mlflow_$A.db
```

`logging.log_dir` is pinned to the directory that `src/configs/h1_performance.yaml:15-31` reads. A
bare `train` would write to `output/experiments/pooled_$N` (`config.py:116-129`).
`skip_guardrail_prompts` stops the sweep from blocking on a prompt
(`src/trading_rl/config_guardrails_runner.py:49`).

**Evaluate each seed** (the out-of-sample per-symbol layout that the published numbers use.
Training's own `seed_N/results.json` covers the first file only and is overwritten here,
`results_io.py:51-56`):

```bash
for s in $(seq 42 51); do
  uv run python src/cli.py evaluate pooled/$N --per-symbol --save-rollout \
    --split test --only metrics --only benchmarks --only stats --no-mlflow \
    --output output/experiments/$N/seed_$s \
    --config-override logging.log_dir=output/experiments/$N/seed_$s \
    --config-override seed=$s
done
```

The checkpoint is auto-selected inside the seed dir (`evaluate_command.py:1070-1098`). `seed=$s`
keeps each seed's own benchmark and eval-symbol seeds (#1427). `--split test` skips the val half.
Tables 4-8 read test (`thesis_mlflow_results.py:1266`).

**Aggregate:** `uv run python scripts/h1_performance_report.py --results-root output/experiments`
gives seed means and labels them "N seeds" (`results_io.py:67-71`). It also prints a per-agent
seed-distribution table (n, mean, std, 95% CI, min, max).
**Export:** `uv run python scripts/export_eval_to_thesis.py pooled/$N --input output/experiments/$N
--experiment-name pooled_$N`.
**Output:**
`output/experiments/$N/seed_{42..51}/{results.json,per_symbol/<SYM>/test_<SYM>_rollout.parquet}`.
**Thesis:** Table 4 (`06-00-results.qmd:100`) re-renders as `mean (std)` from the exported sweep.
Table 5 (`:216`) still shows the reference seed. Update the single-run disclaimer at `06-00-results.qmd:64-67`, and the limitation at
`07-02-limitations-and-future-research.qmd:127-130`.

## #1390: H5 10 us and 5 ms arms under the current latency rule

**Done on 2026-12-19.** All five arms were retrained and evaluated on the full test window at
500,000 steps, and the snapshots and `07-02` were updated. No arm saturated. The steps below are
kept for reference.

Scenarios: `pooled/td3_h5_latency_10us_dsr` (`exec_latency_us: 10.0`) and
`pooled/td3_h5_latency_5ms_dsr` (`5000.0`), each at `train.yaml:60`. Code side: 03e76782 logs
`latency_ticks=<k>` per training episode (`src/trading_rl/trainers/episode_stats.py:381-389`). It
warns "latency_us=... resolved to k=0 rows" when a delay is shorter than the gap
(`src/trading_rl/envs/latency.py:340-366`).

Re-run the **whole ladder**, not only the two stale arms. The 0 us, 100 us and 1 ms snapshots have
no `run.json`, so their code version cannot be checked. The 100 us arm is affected by the same rule
(issue text). One command keeps all five arms on one code version:

```bash
uv run thesis-experiments h5 --config-override training.max_steps=500000
for arm in 0 10us 100us 1ms 5ms; do
  uv run python scripts/export_eval_to_thesis.py pooled/td3_h5_latency_${arm}_dsr \
    --input output/experiments/td3_h5_latency_${arm}_dsr \
    --experiment-name pooled_td3_h5_latency_${arm}_dsr
done
```

`max_steps=500000` matches the published arms (`full.yaml:25-28`). Minimum alternative (two arms
only): `cli.py train` and `cli.py evaluate --per-symbol --save-rollout --only metrics` per arm, with
`logging.log_dir=output/experiments/td3_h5_latency_<arm>_dsr` pinned, using the pattern in
`src/configs/h5_execution_latency.yaml:21-27`.

**Check after training:** in `output/experiments/td3_h5_latency_10us_dsr_train.log`
(`experiments.py:323-325`), expect the k=0 warning and `latency_ticks=0` on almost every episode. If
so, the 10 us arm duplicates the 0 us arm. Decide between keeping it as a documented sub-gap arm
(the stance `experiments.py:122-134` now takes) and dropping it in favor of the H5e one-event arm
(`pooled/td3_h5_events_k1_dsr`).
**Report:** `sensitivity_report.py --config src/configs/h5_execution_latency.yaml` (run by the
pipeline).
**Thesis:** H5 appears only in prose. Rewrite `07-02-limitations-and-future-research.qmd:74-83`: the
claim "every arm with a non-zero delay saturated ... (the 10-microsecond arm was scored on AAPL
only)", the -0.2% to -0.4% range and the +292% figure for the 0 us arm.

## #1259: win/lose rates of Tables 4-8 under the current `_RETURN_EPS`

**Done on 2026-12-19 without a re-evaluation.** The September runs saved every per-step return, so
`scripts/recompute_win_loss_snapshots.py` recomputed the affected fields offline for the 13 snapshots
of Tables 4-8. It first checked that each saved run reproduces its published values. The steps below
are kept for reference and are no longer needed. The script leaves turnover and trade counts as
published.

The current definition: a step counts as a win if `r > _RETURN_EPS` and as a loss if `r <
-_RETURN_EPS`, with `_RETURN_EPS = 1e-12` (`src/trading_rl/evaluation/metrics.py:135`, `:594-595`).
Tables: 4 `tbl-h1-algo-comparison` (`06-00-results.qmd:100`), 5 `tbl-h1-per-symbol` (`:216`), 6
`tbl-h2-transaction-costs` (`06-02-robustness-assessment.qmd:57`), 7 `h3_feature_comparison`
(`:188`) and 8 `tbl-h4-reward-design` (`:294`).

**Step 1. Offline check from the saved rollouts (minutes, TD3 and H2-H4 only).** Rollouts are at
`output/experiments/<name>/per_symbol/<SYM>/test_<SYM>_rollout.parquet` (`evaluate_command.py:398`,
`:1150`). Columns: `action`, `simple_return`, `cumulative_log_return`. No CLI command recomputes
metrics from them. `build_metric_report(returns, benchmark, actions, periods_per_year)`
(`metrics.py:465`) is the library call. For the two rates:

```bash
uv run python - <<'EOF'
import glob, pandas as pd
from trading_rl.evaluation.metrics import _RETURN_EPS
for f in sorted(glob.glob("output/experiments/*/per_symbol/*/test_*_rollout.parquet")):
    r = pd.read_parquet(f)["simple_return"].dropna()
    print(f, round((r > _RETURN_EPS).mean(), 4), round((r < -_RETURN_EPS).mean(), 4))
EOF
```

The issue's expected values: the TD3 six-symbol mean is 14.64/5.62, the H2-H4 zero-fee arm
14.24/5.05, H3 Minimal and H4 Log Return 9.63/9.66, and H3 Full 9.66/9.63.

**Step 2. Re-evaluate the existing checkpoints (no training)** so that every metric (win, lose,
payoff ratio, average drawdown) comes from one code version:

```bash
uv run thesis-experiments h1 --no-train
for h in h2 h3 h4; do
  uv run thesis-experiments $h --no-train \
    --config-override evaluation.eval_fraction=0.1 \
    --config-override training.max_steps=500000
done
```

With `--no-train`, `evaluate` auto-selects the newest checkpoint in the scenario dir
(`experiments.py:575-591`). That selection searches recursively
(`src/trading_rl/trainers/checkpointing.py:36-48`). **Run this before the #859 sweeps write `seed_*`
dirs into the same directories**, or pass `--checkpoint` explicitly. If the September runs are under
`logs/`, prefix each command with `EXPERIMENT_OUTPUT_DIR=logs` (`full.yaml:2-4`).

**Step 3. Export** 13 snapshots: the H1 TD3, DDPG, PPO and Random scenarios, all four H2 arms, all
three H3 arms and both H4 arms. Use the `export_eval_to_thesis.py <scenario> --input
output/experiments/<name> --experiment-name pooled_<name>` pattern above. Linear is already current
(snapshot dated 2026-12-10).
**Thesis:** Tables 4-8 re-render from the snapshots. Replace the hard-coded `$20.4\%$` at
`06-03-performance-evaluation.qmd:354` and `:405` (expected 14.6%) with a macro, and check that
"approximately 10%" for the passive benchmarks still holds. The legends at `06-00-results.qmd:199`,
`06-02-robustness-assessment.qmd:100`, `:230` and `:328` may add "beyond round-off".

## Cost

Formula (estimate. T and E are **not recorded anywhere** and must be measured in checklist step 2):

`process-hours = S_train / (3600 * T) + N_eval * E`

S_train is total environment steps. T is training throughput in env steps/s per process (separately
for TD3/DDPG and PPO). N_eval is the number of evaluate calls. E is hours per call (inferred above
as about 2.5 h for a full val+test H1 evaluation, probably less with `--split test`). Wall time is
process-hours divided by the number of concurrent processes. RAM limits concurrency: each process
holds its own val split (`experiments.py:280-285`, default `--max-parallel 2`).

| Grid | S_train | N_eval | Train h at T=100 / 300 steps/s (illustrative) |
|---|---|---|---|
| Reviewer literal: 10 seeds x 4 algos x 6 instruments, one model per instrument | 540.1 M | 240 | 1500 / 500. No per-instrument scenarios exist for these configs. |
| Full pooled grid: 10 seeds x {TD3, DDPG, PPO, Random} | 90.0 M | 40 | 250 / 83 |
| 10 seeds, AAPL only (pooled training, AAPL scored) | 90.0 M | 40, 26% of eval steps | 250 / 83. Saves eval only. |
| 5 seeds x 4 algos | 45.0 M | 20 | 125 / 42 |
| **Recommended Tier 1:** 10 x TD3 + 10 x Random | 30.0 M | 20 | 83 / 28 |
| Tier 2 add-on: 5 x DDPG + 5 x PPO | +30.0 M | +10 | +83 / +28 |
| #1390: H5 ladder, 5 arms x 500k | 2.5 M | 5 | 7 / 2.3 |
| #1259: done offline, no runs needed | 0 | 0 | 0 |

"AAPL only" does not buy what the issue hoped. Training cost is set by `max_steps`, not by the
number of instruments, so dropping instruments saves only evaluation time. Training on AAPL alone
would also be a different configuration from the headline result.

**Recommendation:** Tier 1. TD3 against Random is the contrast the H1 claim rests on: the learners
"are not expected to separate from each other" (`experiments.py:856-859`). Random costs evaluation
time only. Ten seeds on these two arms give a distribution for every Table 4 metric of the agent the
thesis argues for, at about a third of the full grid's training. Add Tier 2 (5 seeds each, or 10 if
time allows) so that DDPG and PPO are not left single-seed beside a 10-seed TD3.

## Ordered checklist

1. Restore `data/raw/stocks/daily/{AAPL,AMZN,AVGO,META,MSFT,TSLA}` (the 24 files in
   `train.yaml:3-28`). Run `uv run python src/cli.py data prepare
   pooled/td3_hft_lob_state_space_pooled_streaming_selected_dsr`. Confirm that the September
   checkpoints and rollouts exist under `output/experiments/` or `logs/`.
2. Calibrate T: time a 50k-step run with `uv run python src/cli.py train
   pooled/td3_hft_lob_state_space_pooled_streaming_selected_dsr --config-override
   training.max_steps=50000 --config-override logging.log_dir=output/calibration/td3
   --config-override training.skip_guardrail_prompts=true` (profiling level 2 prints stage wall
   times, `config.py:596-606`). Repeat for PPO. Fill T into the cost table.
3. #1259: done (see above).
4. No longer needed.
5. #1390: `thesis-experiments h5` at 500k, inspect the `latency_ticks` and k=0 warnings, decide the
   10 us arm, export, rewrite `07-02:74-83`, commit.
6. #859 Tier 1: TD3 and Random sweeps (seeds 42..51) and per-seed evaluation. These evaluations
   already use the current `_RETURN_EPS`, so the #1259 numbers come out of them consistently.
7. Export the sweeps (the exporter/table gap is closed, see Facts). Run
   `h1_performance_report.py`. Update `06-00:64-67` and `07-02:127-130`.
8. #859 Tier 2: DDPG and PPO sweeps if budget allows. Re-export and commit.

Shared work: the 0 us H5 arm, the H2 0 bp arm, H3 Selected and H4 DSR are config clones of the H1
agent at 500k steps (`experiments.py:73-76`, `:85`, `:140`). The pipeline trains each as a separate
run. H2-H4 multi-seed runs are outside the scope of #859.
