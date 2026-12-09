# CLI naming: this repository and uqf

112 places where the two command lines name the same kind of thing differently, or use one
name for different things, as of 2026-12-08. They follow from 13 rules, one per section. Every
command and option was read from the code of both repositories. Options shared by the
`thesis-experiments` commands are listed once, under `h1`.

The proposals follow what widely used tools do (`git`, `docker`, `kubectl`, `gh`): noun then verb,
`--yes`, `--output`, `--verbose`. Where those do not settle it, the spelling already used in one of
the two repositories wins. `--config-override` stays, because `CLAUDE.md` prescribes it.

Nothing is renamed yet.

## Commands: noun, then verb, singular noun

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 1 | thesis | `checkpoints` | `uqs target list` | checkpoint list |
| 2 | thesis | `checkpoints --delete` | `uqs target remove` | checkpoint remove |
| 3 | thesis | `checkpoints --delete-all` | `uqs target remove` | checkpoint remove --all |
| 4 | thesis | `experiments` | `uqs target list` | experiment list |
| 5 | thesis | `experiments --delete` | `uqs target remove` | experiment remove |
| 6 | thesis | `experiments --delete-all` | `uqs target remove` | experiment remove --all |
| 7 | thesis | `experiments --purge` | `uqs deploy prune` | experiment prune |
| 8 | thesis | `scenarios` | `uqs target list` | scenario list |
| 9 | thesis | `scenarios --delete` | `uqs job remove` | scenario remove |
| 10 | thesis | `scenarios --delete-all` | `uqs job remove` | scenario remove --all |
| 11 | thesis | `artifacts` | `uqs target list` | artifact list |
| 12 | thesis | `artifacts --delete` | `uqs target remove` | artifact remove |
| 13 | thesis | `artifacts --delete-all` | `uqs target remove` | artifact remove --all |
| 14 | thesis | `ps` | `uqs job runs list` | run list |
| 15 | thesis | `attach` | `uqs job runs status` | run status (in uqf, attach connects a job to a stack) |
| 16 | thesis | `prepare-data` | `uqs data replay` | data prepare |
| 17 | thesis | `collect-results` | `uqs data replay` | result collect |
| 18 | thesis | `feature-research` | `uqs job new` | feature select |
| 19 | thesis | `validate config` | `uqs config get` | config check |
| 20 | thesis | `validate data` | `uqs data hdb-check` | data check |
| 21 | thesis | `validate guardrails` | `uqs target check` | guardrail check |
| 22 | thesis | `peek dataset` | `uqs job preview` | data preview |
| 23 | thesis | `peek configs` | `uqs config get` | config list |
| 24 | thesis | `data generate --list` | `uqs target list` | data list |
| 25 | thesis | `data generate --copy` | `uqs job install` | data copy |
| 26 | thesis | `thesis-export --list` | `uqs target list` | thesis-export list |
| 27 | uqf | `uqs list` | `scenarios` | process list |
| 28 | uqf | `uqs remove output` | `data generate` | output remove |
| 29 | uqf | `uqs remove checkpoint` | `checkpoints` | checkpoint remove |
| 30 | uqf | `uqs data hdb-check` | `validate data` | data check |

## Choosing the thing to act on: a positional argument

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 31 | thesis | `train --config` | `uqs job backfill WORKER` | train SCENARIO |
| 32 | thesis | `evaluate --config` | `uqs job backfill WORKER` | evaluate SCENARIO |
| 33 | thesis | `prepare-data --scenario` | `uqs job preview JOB` | SCENARIO |
| 34 | thesis | `validate config --scenario` | `uqs target check NAME` | SCENARIO |
| 35 | thesis | `validate data --scenario` | `uqs target check NAME` | SCENARIO |
| 36 | thesis | `validate guardrails --scenario` | `uqs target check NAME` | SCENARIO |
| 37 | thesis | `peek dataset --scenario` | `uqs job preview JOB` | SCENARIO |
| 38 | thesis | `feature-research --scenario` | `uqs job preview JOB` | SCENARIO |
| 39 | thesis | `data generate --scenario` | `uqs job new NAME` | SCENARIO |
| 40 | thesis | `artifacts --run-id` | `uqs job runs show RUN_ID` | RUN_ID |
| 41 | thesis | `export_eval_to_thesis.py --scenario` | `uqs job preview JOB` | SCENARIO |
| 42 | thesis | `export_peek_to_thesis.py --scenario` | `uqs job preview JOB` | SCENARIO |
| 43 | thesis | `export_streaming_feature_correlations_to_thesis.py --scenario` | `uqs job preview JOB` | SCENARIO |
| 44 | thesis | `export_streaming_feature_stats_to_thesis.py --scenario` | `uqs job preview JOB` | SCENARIO |
| 45 | thesis | `export_rollout_plots_to_thesis.py --run-id` | `uqs job runs show RUN_ID` | RUN_ID |

## Logging: --verbose / -v, once, as a global option

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 46 | uqf | `uqs --debug` | `cli.py --verbose` | --verbose / -v |
| 47 | uqf | `uqs summary --debug` | `cli.py --verbose` | global --verbose |
| 48 | uqf | `uqs job backfill --debug` | `cli.py --verbose` | global --verbose |
| 49 | uqf | `flatten_contexts.py --debug` | `export_eval_to_thesis.py --verbose` | --verbose / -v |
| 50 | thesis | `train --verbose` | `uqs --debug` | global --verbose only |
| 51 | thesis | `validate data --verbose` | `uqs --debug` | --details (it prints more rows, not more logs) |
| 52 | thesis | `thesis-experiments h1 --debug` | `uqs --debug` | --set debug (it picks a small dataset, not a log level) |

## Skipping a question: --yes / -y. --force only overrides a safety check

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 53 | thesis | `checkpoints --force` | `uqs job remove --yes` | --yes / -y |
| 54 | thesis | `experiments --force` | `uqs job remove --yes` | --yes / -y |
| 55 | thesis | `scenarios --force` | `uqs job remove --yes` | --yes / -y |
| 56 | thesis | `artifacts --force` | `uqs job remove --yes` | --yes / -y |

## Where output goes: --output / -o

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 57 | thesis | `evaluate --output-dir` | `uqs deploy build --output` | --output / -o |
| 58 | thesis | `collect-results --output-dir` | `uqs deploy build --output` | --output / -o |
| 59 | thesis | `data generate --output-dir` | `uqs deploy build --output` | --output / -o (a path, replaces both) |
| 60 | thesis | `data generate --output-file` | `uqs deploy build --output` | --output / -o (a path, replaces both) |
| 61 | thesis | `fetch_stocks.py --output-dir` | `uqs deploy build --output` | --output / -o |
| 62 | thesis | `download_thesis_stock_data.py --output-dir` | `uqs deploy build --output` | --output / -o |
| 63 | thesis | `compare_equity_curves.py --output-dir` | `uqs deploy build --output` | --output / -o |
| 64 | thesis | `downsample_to_1s.py --dst` | `uqs deploy build --output` | --output / -o |
| 65 | thesis | `download_stocks_from_gdrive.py --dest` | `uqs deploy build --output` | --output / -o |
| 66 | thesis | `peek dataset --export` | `uqs list --export` | --output / -o (a switch here, a file name in uqf) |
| 67 | uqf | `uqs summary --export` | `evaluate --output-dir` | --output / -o |
| 68 | uqf | `uqs list --export` | `evaluate --output-dir` | --output / -o |
| 69 | uqf | `uqs query --export` | `evaluate --output-dir` | --output / -o |
| 70 | uqf | `uqs schema --export` | `evaluate --output-dir` | --output / -o |
| 71 | uqf | `uqs config get --export` | `evaluate --output-dir` | --output / -o |
| 72 | uqf | `flatten_contexts.py --out` | `compare_equity_curves.py --output-dir` | --output / -o |
| 73 | uqf | `contract_surface.py --out` | `compare_equity_curves.py --output-dir` | --output / -o |
| 74 | uqf | `dump_databento_duckdb.py --out` | `fetch_stocks.py --output-dir` | --output / -o |
| 75 | uqf | `make_fx_deals_duckdb.py --out` | `fetch_stocks.py --output-dir` | --output / -o |

## Where input comes from: --input

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 76 | thesis | `data generate --source-file` | `uqs data seed --from` | --input |
| 77 | thesis | `data generate --source-dir` | `uqs data replay --dir` | --input |
| 78 | thesis | `evaluate --data-path` | `uqs data replay --dir` | --input |
| 79 | thesis | `downsample_to_1s.py --src` | `dump_databento_duckdb.py --source` | --input |
| 80 | thesis | `export_observation_sample_to_thesis.py --source` | `uqs data seed --from` | --input |
| 81 | thesis | `export_eval_to_thesis.py --output-dir` | `uqs data seed --from` | --input (it is read, not written) |
| 82 | uqf | `dump_databento_duckdb.py --source` | `downsample_to_1s.py --src` | --input |
| 83 | uqf | `uqs data seed --from` | `data generate --source-file` | --input (--from is a time elsewhere) |
| 84 | uqf | `uqs data replay --dir` | `data generate --source-dir` | --input |

## Time ranges: --from / --to

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 85 | thesis | `data generate --start-date` | `uqs job backfill --from` | --from |
| 86 | thesis | `data generate --end-date` | `uqs job backfill --to` | --to |
| 87 | thesis | `fetch_stocks.py --start-date` | `uqs job backfill --from` | --from |
| 88 | thesis | `fetch_stocks.py --end-date` | `uqs job backfill --to` | --to |
| 89 | uqf | `make_fx_deals_duckdb.py --start` | `data generate --start-date` | --from |

## How many: --limit / -n

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 90 | thesis | `peek dataset --top` | `uqs deploy history --limit` | --limit / -n |
| 91 | thesis | `peek configs --top` | `uqs deploy history --limit` | --limit / -n |
| 92 | thesis | `artifacts --max-runs` | `uqs deploy history --limit` | --limit / -n |
| 93 | thesis | `export_observation_sample_to_thesis.py --max-rows` | `uqs deploy history --limit` | --limit / -n |

## Switching something off: --no-X

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 94 | thesis | `thesis-experiments h1 --skip-train` | `uqs job attach --no-start` | --no-train |
| 95 | thesis | `thesis-experiments h1 --skip-eval` | `uqs deploy status --no-health` | --no-evaluate |
| 96 | thesis | `thesis-experiments h1 --skip-guardrails` | `stack_smoke.py --no-restart` | --no-guardrails |
| 97 | thesis | `download_thesis_stock_data.py --skip-filter` | `uqs job attach --no-start` | --no-filter |

## Refreshing a view: --watch and --interval

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 98 | uqf | `uqs summary --every` | `attach --interval` | --watch --interval SECONDS |
| 99 | uqf | `uqs schema --every` | `attach --interval` | --watch --interval SECONDS |

## Limits on time: --X-timeout, in seconds

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 100 | thesis | `thesis-experiments h1 --max-train-seconds` | `uqs deploy push --command-timeout` | --train-timeout |

## Choosing a variant: --kind

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 101 | thesis | `data generate --sine-wave` | `uqs job new --kind` | --kind sine-wave |
| 102 | thesis | `data generate --upward-drift` | `uqs job new --kind` | --kind upward-drift |

## Short flags keep one meaning: -o output, -n limit, -f follow

| # | Change in | Today | The other repo | Proposed |
| --- | --- | --- | --- | --- |
| 103 | thesis | `train -o` | `contract_surface.py -o` | drop -o, keep --config-override |
| 104 | thesis | `evaluate -o` | `contract_surface.py -o` | drop -o, keep --config-override |
| 105 | thesis | `prepare-data -o` | `contract_surface.py -o` | drop -o, keep --config-override |
| 106 | thesis | `validate config -o` | `contract_surface.py -o` | drop -o, keep --config-override |
| 107 | thesis | `peek dataset -o` | `contract_surface.py -o` | drop -o, keep --config-override |
| 108 | thesis | `thesis-experiments h1 -o` | `contract_surface.py -o` | drop -o, keep --config-override |
| 109 | thesis | `train -n` | `uqs logs -n` | drop -n, keep --name |
| 110 | thesis | `peek configs -f` | `uqs logs -f` | drop -f, keep --filter |
| 111 | thesis | `diff_scenarios.py -f` | `uqs logs -f` | drop -f, keep --file |
| 112 | uqf | `uqs remove output -n` | `peek dataset -n` | drop -n, keep --dry-run |
