# CLI naming: this repository and uqf

111 places where the two command lines named the same kind of thing differently, or used one
name for different things, as of 2026-12-08. The 92 in this repository are renamed; the old
names still work and print the new one. The 19 in uqf are proposals. Options shared by the
`thesis-experiments` commands are listed once, under `h1`.

Deliberately left different: uqf's `--from` / `--to` accept times and exclude the end, while
`--start-date` / `--end-date` here are whole days and include it. `--export` means "print and also
save a copy" in both.

The convention itself is in [overview.md](overview.md#naming-conventions).

## Commands: noun, then verb, singular noun

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | thesis | `checkpoints` | `uqs target list` | checkpoint list | done |
| 2 | thesis | `checkpoints --delete` | `uqs target remove` | checkpoint remove | done |
| 3 | thesis | `checkpoints --delete-all` | `uqs target remove` | checkpoint remove --all | done |
| 4 | thesis | `experiments` | `uqs target list` | experiment list | done |
| 5 | thesis | `experiments --delete` | `uqs target remove` | experiment remove | done |
| 6 | thesis | `experiments --delete-all` | `uqs target remove` | experiment remove --all | done |
| 7 | thesis | `experiments --purge` | `uqs deploy prune` | experiment prune | done |
| 8 | thesis | `scenarios` | `uqs target list` | scenario list | done |
| 9 | thesis | `scenarios --delete` | `uqs job remove` | scenario remove | done |
| 10 | thesis | `scenarios --delete-all` | `uqs job remove` | scenario remove --all | done |
| 11 | thesis | `artifacts` | `uqs target list` | artifact list | done |
| 12 | thesis | `artifacts --delete` | `uqs target remove` | artifact remove | done |
| 13 | thesis | `artifacts --delete-all` | `uqs target remove` | artifact remove --all | done |
| 14 | thesis | `ps` | `uqs job runs list` | run list | done |
| 15 | thesis | `attach` | `uqs job runs status` | run status (in uqf, attach connects a job to a stack) | done |
| 16 | thesis | `prepare-data` | `uqs data replay` | data prepare | done |
| 17 | thesis | `collect-results` | `uqs data replay` | result collect | done |
| 18 | thesis | `feature-research` | `uqs job new` | feature select | done |
| 19 | thesis | `validate config` | `uqs config get` | config check | done |
| 20 | thesis | `validate data` | `uqs data hdb-check` | data check | done |
| 21 | thesis | `validate guardrails` | `uqs target check` | guardrail check | done |
| 22 | thesis | `peek dataset` | `uqs job preview` | data preview | done |
| 23 | thesis | `peek configs` | `uqs config get` | config list | done |
| 24 | thesis | `data generate --list` | `uqs target list` | data list | done |
| 25 | thesis | `data generate --copy` | `uqs job install` | data copy | done |
| 26 | thesis | `thesis-export --list` | `uqs target list` | thesis-export list | done |
| 27 | uqf | `uqs list` | `scenarios` | process list | proposed |
| 28 | uqf | `uqs remove output` | `data generate` | output remove | proposed |
| 29 | uqf | `uqs remove checkpoint` | `checkpoints` | checkpoint remove | proposed |
| 30 | uqf | `uqs data hdb-check` | `validate data` | data check | proposed |

## Choosing the thing to act on: a positional argument

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 31 | thesis | `train --config` | `uqs job backfill WORKER` | train SCENARIO | done |
| 32 | thesis | `evaluate --config` | `uqs job backfill WORKER` | evaluate SCENARIO | done |
| 33 | thesis | `prepare-data --scenario` | `uqs job preview JOB` | SCENARIO | done |
| 34 | thesis | `validate config --scenario` | `uqs target check NAME` | SCENARIO | done |
| 35 | thesis | `validate data --scenario` | `uqs target check NAME` | SCENARIO | done |
| 36 | thesis | `validate guardrails --scenario` | `uqs target check NAME` | SCENARIO | done |
| 37 | thesis | `peek dataset --scenario` | `uqs job preview JOB` | SCENARIO | done |
| 38 | thesis | `feature-research --scenario` | `uqs job preview JOB` | SCENARIO | done |
| 39 | thesis | `data generate --scenario` | `uqs job new NAME` | SCENARIO | done |
| 40 | thesis | `artifacts --run-id` | `uqs job runs show RUN_ID` | RUN_ID | done |
| 41 | thesis | `export_eval_to_thesis.py --scenario` | `uqs job preview JOB` | SCENARIO | done |
| 42 | thesis | `export_peek_to_thesis.py --scenario` | `uqs job preview JOB` | SCENARIO | done |
| 43 | thesis | `export_streaming_feature_correlations_to_thesis.py --scenario` | `uqs job preview JOB` | SCENARIO | done |
| 44 | thesis | `export_streaming_feature_stats_to_thesis.py --scenario` | `uqs job preview JOB` | SCENARIO | done |
| 45 | thesis | `export_rollout_plots_to_thesis.py --run-id` | `uqs job runs show RUN_ID` | RUN_ID | done |

## Logging: --verbose / -v, once, as a global option

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 46 | uqf | `uqs --debug` | `cli.py --verbose` | --verbose / -v | proposed |
| 47 | uqf | `uqs summary --debug` | `cli.py --verbose` | global --verbose | proposed |
| 48 | uqf | `uqs job backfill --debug` | `cli.py --verbose` | global --verbose | proposed |
| 49 | uqf | `flatten_contexts.py --debug` | `export_eval_to_thesis.py --verbose` | --verbose / -v | proposed |
| 50 | thesis | `train --verbose` | `uqs --debug` | global --verbose only | done |
| 51 | thesis | `validate data --verbose` | `uqs --debug` | --details (it prints more rows, not more logs) | done |
| 52 | thesis | `thesis-experiments h1 --debug` | `uqs --debug` | --set debug (it picks a small dataset, not a log level) | done |

## Skipping a question: --yes / -y. --force only overrides a safety check

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 53 | thesis | `checkpoints --force` | `uqs job remove --yes` | --yes / -y | done |
| 54 | thesis | `experiments --force` | `uqs job remove --yes` | --yes / -y | done |
| 55 | thesis | `scenarios --force` | `uqs job remove --yes` | --yes / -y | done |
| 56 | thesis | `artifacts --force` | `uqs job remove --yes` | --yes / -y | done |

## Where output goes: --output / -o

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 57 | thesis | `evaluate --output-dir` | `uqs deploy build --output` | --output (no -o while it still means an override) | done |
| 58 | thesis | `collect-results --output-dir` | `uqs deploy build --output` | --output / -o | done |
| 59 | thesis | `data generate --output-dir` | `uqs deploy build --output` | --output / -o (one path) | done |
| 60 | thesis | `data generate --output-file` | `uqs deploy build --output` | --output / -o (one path) | done |
| 61 | thesis | `fetch_stocks.py --output-dir` | `uqs deploy build --output` | --output / -o | done |
| 62 | thesis | `download_thesis_stock_data.py --output-dir` | `uqs deploy build --output` | --output / -o | done |
| 63 | thesis | `fetch_crypto.py --output-dir` | `uqs deploy build --output` | --output / -o | done |
| 64 | thesis | `compare_equity_curves.py --output-dir` | `uqs deploy build --output` | --output / -o | done |
| 65 | thesis | `downsample_to_1s.py --dst` | `uqs deploy build --output` | --output / -o | done |
| 66 | thesis | `download_stocks_from_gdrive.py --dest` | `uqs deploy build --output` | --output / -o | done |
| 67 | uqf | `flatten_contexts.py --out` | `compare_equity_curves.py --output-dir` | --output / -o | proposed |
| 68 | uqf | `contract_surface.py --out` | `compare_equity_curves.py --output-dir` | --output / -o | proposed |
| 69 | uqf | `dump_databento_duckdb.py --out` | `fetch_stocks.py --output-dir` | --output / -o | proposed |
| 70 | uqf | `make_fx_deals_duckdb.py --out` | `fetch_stocks.py --output-dir` | --output / -o | proposed |

## Where input comes from: --input

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 71 | thesis | `data generate --source-file` | `uqs data seed --from` | --input | done |
| 72 | thesis | `data generate --source-dir` | `uqs data replay --dir` | --input | done |
| 73 | thesis | `evaluate --data-path` | `uqs data replay --dir` | --input | done |
| 74 | thesis | `downsample_to_1s.py --src` | `dump_databento_duckdb.py --source` | --input | done |
| 75 | thesis | `export_observation_sample_to_thesis.py --source` | `uqs data seed --from` | --input | done |
| 76 | thesis | `export_eval_to_thesis.py --output-dir` | `uqs data seed --from` | --input (it is read, not written) | done |
| 77 | uqf | `dump_databento_duckdb.py --source` | `downsample_to_1s.py --src` | --input | proposed |
| 78 | uqf | `uqs data seed --from` | `train --from-checkpoint` | --from-runtime (it names a runtime; --from is a time) | proposed |
| 79 | uqf | `uqs data replay --dir` | `data generate --source-dir` | --input | proposed |

## Dates: --start-date / --end-date for whole days, --from / --to for times

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 80 | uqf | `make_fx_deals_duckdb.py --start` | `data generate --start-date` | --start-date | proposed |

## How many: --limit / -n

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 81 | thesis | `peek dataset --top` | `uqs deploy history --limit` | --limit / -n | done |
| 82 | thesis | `peek configs --top` | `uqs deploy history --limit` | --limit / -n | done |
| 83 | thesis | `artifacts --max-runs` | `uqs deploy history --limit` | --limit / -n | done |
| 84 | thesis | `export_observation_sample_to_thesis.py --max-rows` | `uqs deploy history --limit` | --limit / -n | done |

## Switching something off: --no-STEP; --skip is for passing over items

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 85 | thesis | `validate data --no-nan` | `uqs deploy status --no-health` | --no-nan-check (it turns a check off) | done |
| 86 | thesis | `validate data --no-inf` | `uqs deploy status --no-health` | --no-inf-check (it turns a check off) | done |
| 87 | thesis | `validate data --no-duplicates` | `uqs deploy status --no-health` | --no-duplicate-check (it turns a check off) | done |
| 88 | thesis | `validate data --no-zero-variance` | `uqs deploy status --no-health` | --no-zero-variance-check (it turns a check off) | done |
| 89 | thesis | `validate data --no-lob-deltas` | `uqs deploy status --no-health` | --no-lob-delta-check (it turns a check off) | done |
| 90 | thesis | `validate data --no-temporal-order` | `uqs deploy status --no-health` | --no-temporal-order-check (it turns a check off) | done |
| 91 | thesis | `validate data --no-overlap` | `uqs deploy status --no-health` | --no-overlap-check (it turns a check off) | done |
| 92 | thesis | `validate data --no-sizes` | `uqs deploy status --no-health` | --no-size-check (it turns a check off) | done |
| 93 | thesis | `thesis-experiments h1 --skip-train` | `uqs job attach --no-start` | --no-train | done |
| 94 | thesis | `thesis-experiments h1 --skip-eval` | `uqs deploy status --no-health` | --no-evaluate | done |
| 95 | thesis | `thesis-experiments h1 --skip-guardrails` | `stack_smoke.py --no-restart` | --no-guardrails | done |
| 96 | thesis | `download_thesis_stock_data.py --skip-filter` | `uqs job attach --no-start` | --no-filter | done |

## Refreshing a view: --watch and --interval

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 97 | uqf | `uqs summary --every` | `attach --interval` | --watch --interval SECONDS | proposed |
| 98 | uqf | `uqs schema --every` | `attach --interval` | --watch --interval SECONDS | proposed |

## Limits on time: --X-timeout, in seconds

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 99 | thesis | `thesis-experiments h1 --max-train-seconds` | `uqs deploy push --command-timeout` | --train-timeout | done |

## Choosing a variant: --kind

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 100 | thesis | `data generate --sine-wave` | `uqs job new --kind` | --kind sine-wave | done |
| 101 | thesis | `data generate --upward-drift` | `uqs job new --kind` | --kind upward-drift | done |

## Short flags keep one meaning: -o output, -n limit, -f follow

| # | Repository | Before | The other repo | New name | Status |
| --- | --- | --- | --- | --- | --- |
| 102 | thesis | `train -o` | `contract_surface.py -o` | drop -o, keep --config-override | done |
| 103 | thesis | `evaluate -o` | `contract_surface.py -o` | drop -o, keep --config-override | done |
| 104 | thesis | `prepare-data -o` | `contract_surface.py -o` | drop -o, keep --config-override | done |
| 105 | thesis | `validate config -o` | `contract_surface.py -o` | drop -o, keep --config-override | done |
| 106 | thesis | `peek dataset -o` | `contract_surface.py -o` | drop -o, keep --config-override | done |
| 107 | thesis | `thesis-experiments h1 -o` | `contract_surface.py -o` | drop -o, keep --config-override | done |
| 108 | thesis | `train -n` | `uqs logs -n` | drop -n, keep --name | done |
| 109 | thesis | `peek configs -f` | `uqs logs -f` | drop -f, keep --filter | done |
| 110 | thesis | `diff_scenarios.py -f` | `uqs logs -f` | drop -f, keep --file | done |
| 111 | uqf | `uqs remove output -n` | `peek dataset -n` | drop -n, keep --dry-run | proposed |
