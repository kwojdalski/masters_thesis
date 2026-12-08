# Code bug audit, December 2026

127 bugs that existed on `master` at `a0436169`, grouped by severity with the most
important first. They were reproduced by running code or confirmed in the source.
Mistakes made and corrected during the audit are not counted, nor are text issues in
the thesis.

- **High:** wrong training, wrong results or lost work in a main feature
- **Medium:** wrong output or a broken feature under particular options
- **Low:** dormant, cosmetic or rarely reached

Paths are relative to `src/trading_rl/`, `src/` or the repository root.

Three are not changed by default, because that would alter the inputs of existing
checkpoints: 2 (`filter_lob_keep_trades`) and 8 (`normalization_epsilon`) have an
opt-in fix, and 117 is open.

## High (26)

| # | Where | What was wrong | Fixed in |
| --- | --- | --- | --- |
| 1 | `trainers/warmup.py` | TD3, DDPG and SAC collected without random warmup, and TD3 and DDPG without exploration noise, since TorchRL 0.11. The stored thesis runs are affected | `0cdc7f0a` |
| 2 | `data/lob_filters.py` | The order-book filter deleted trades recorded before their book update: 65% of AAPL's prints on 2026-03-02, before the trade-flow features read them | `9af2ed5a` |
| 3 | `evaluation/metrics.py` | Broker round-off counted as wins and losses and diluted average drawdown. On AAPL the non-zero share was 21% to 45% instead of 12.35% | `5aaeae77` |
| 4 | `cli/commands/evaluate_command.py` | evaluate picked the newest file: for the H1 TD3 run the 100k-step checkpoint, not the 3M one | `d5cfc03a` |
| 5 | `data/preparation.py` | Per-day training kept old features after a change of feature parameters, while validation got the new ones | `38d0df68` |
| 6 | `envs/builder.py` | Training read every file in a memmap directory shared by 35 scenarios, including leftovers of larger runs | `3c19d9c2` |
| 7 | `envs/builder.py` | Training ignored the row limit, so a larger cache put validation rows into training | `3c19d9c2` |
| 8 | `features/base.py` | Normalisation floors the standard deviation at 0.01, so two of ten market inputs reach the policy near zero. Opt-in fix | `73d258af` |
| 9 | `continuous_action_wrapper.py` | The continuous gym_trading_env backend ignored the action and was always short | `acbc2769` |
| 10 | `trainers/ppo.py` | The PPO entropy weight was ignored and always 0.01 | `48f3c2c5` |
| 11 | `models.py` | Recurrent PPO acted without memory while its updates assumed memory | `e3e8671b` |
| 12 | `envs/builder.py`, `envs/trading_envs.py` | log_return on gym_anytrading was a price difference times 10000, then compounded as a return (inf or -100%) | `a6f51df1` |
| 13 | `cli/commands/evaluate_command.py` | evaluate --per-symbol reused prepared files built with other features or filters | `ca49444b` |
| 14 | `cli.py` | checkpoints --delete-all targeted logs/, where the old runs are, and missed new ones | `ffb24186` |
| 15 | `mcp_server/server.py` | The MCP checkpoints tool had the same destructive default | `5d974145` |
| 16 | `evaluation/plots.py` | The allocation figure's "500-step" mean covered 9,500 steps | `ba59399b` |
| 17 | `cli/commands/peek_command.py` | Split timing and spans came from one symbol beside six symbols' row counts | `757876e2` |
| 18 | `features/selector.py`, `feature_research/service.py` | Rolling IC paired features with other rows when timestamps repeat, which changed the feature ranking | `c8139d88` |
| 19 | `feature_research/config.py` | Feature research dropped filter_lob_levels and other keys, so features were scored on rows training never sees | `c8139d88` |
| 20 | `config.py` | Values from YAML and overrides were never validated: negative fees or tau=7 went through | `16a0ce1a` |
| 21 | `trainers/episode_stats.py` | Logged portfolio value applied reward_scale in the wrong direction (0.0016 or 4.9e9 for 10000) | `af4fffb7` |
| 22 | `configs/experiment_sets` | Experiments were written to logs/ and exported from output/experiments | `5d974145` |
| 23 | `masters_thesis/export/stages.py` | Two export stages lacked required arguments, which aborts a local render | `f4ec1275` |
| 24 | `evaluation/returns.py` | Strategy and benchmark returns were paired one step apart: beta near 0 for an always-long agent on one-step bars | `ca49444b` |
| 25 | `features/base.py` | Time-weighted normalisation made every checkpoint of the run unreadable | `ccf9dab5` |
| 26 | `evaluation/policy_loader.py` | PPO policies trained on gym_anytrading, including two shipped scenarios, could not be evaluated | `8720beb4` |

## Medium (64)

| # | Where | What was wrong | Fixed in |
| --- | --- | --- | --- |
| 27 | `data_loading.py` | Same seed, different episode order, depending on whether the run built the cache | `49020049` |
| 28 | `data/preparation.py` | Pooled mode could train on a file built from another source or row filter | `3c19d9c2` |
| 29 | `data/preparation.py` | The feature cache stored a truncated dataset and served it to configs asking for more | `38d0df68` |
| 30 | `data/cache.py` | The feature cache ignored train_size for running statistics that carry over sessions | `3c19d9c2` |
| 31 | `cli/commands/evaluate_command.py` | The evaluation cache was keyed by the feature file's path, not its content | `37494db4` |
| 32 | `cli/commands/evaluate_command.py` | Without prepared files, --per-symbol ignored the validation and test sizes | `ca49444b` |
| 33 | `cli/commands/evaluate_command.py` | The same path ignored max_rows_per_file | `ca49444b` |
| 34 | `cli/commands/evaluate_command.py` | Discrete action indices were reported as positions | `a11f667c` |
| 35 | `evaluation/evaluator.py`, `evaluation/report.py` | On the continuous backend, turnover and time long described raw actions, not executed positions | `a11f667c` |
| 36 | `evaluation/benchmarks.py` | TWAP and VWAP were scored with buy-and-hold's position | `5c127c74` |
| 37 | `evaluation/metrics.py` | The holding period of constant benchmarks was in bars, the agent's in steps | `5c127c74` |
| 38 | `cli/commands/evaluate_command.py`, `pipeline/evaluation.py` | The random row averaged return paths first, hiding most of its volatility | `ca49444b` |
| 39 | `cli/commands/evaluate_command.py` | Significance against random was tested on that average | `ca49444b` |
| 40 | `evaluation/statistical_tests.py` | The comparison table beside the tests had the same averaging error | `2c10c492` |
| 41 | `evaluation/statistical_test_registry.py` | Bootstrap and permutation tests could not be seeded, so p-values did not reproduce | `16a0ce1a` |
| 42 | `pipeline/evaluation.py`, `evaluation/report.py`, `evaluation/statistical_benchmarks.py` | Scaled and clipped rewards were compounded as returns | `7383162e` |
| 43 | `rewards/dsr_wrapper.py` | Differential Sharpe on gym_anytrading forex did not react while long | `a6f51df1` |
| 44 | `envs/builder.py` | gym_anytrading cut longer datasets to the length of the bundled one | `a6f51df1` |
| 45 | `envs/builder.py` | gym_anytrading ignored trading_fees | `a6f51df1` |
| 46 | `envs/builder.py` | reward_scale was silently ignored with log_return outside tradingenv | `a6f51df1` |
| 47 | `trainers/sac.py` | SAC could only start if a TD3 or DDPG trainer had run in the same process | `719d2c4d` |
| 48 | `evaluation/policy_loader.py` | evaluate could not load SAC checkpoints | `e3ccccd4` |
| 49 | `trainers/recurrent_ppo.py` | Recurrent PPO crashed when its trainer was built | `8e886783` |
| 50 | `configs/scenarios` | Three DDPG scenarios used a backend that rejects DDPG | `65345d0f` |
| 51 | `configs/scenarios/synthetic` | Two of them also had too little warmup to pass the guardrails | `b2253e74` |
| 52 | `pipeline/checkpoint.py`, `trainers/base.py` | --additional-steps stopped at the original max_steps | `fec14884` |
| 53 | `pipeline/checkpoint.py` | Resumed runs logged summed rewards as portfolio value | `fec14884` |
| 54 | `trainers/training_loop.py` | Periodic and interrupt checkpoints ignored save_buffer | `fec14884` |
| 55 | `trainers/training_loop.py` | They also lacked the feature scaler state | `fec14884` |
| 56 | `cli/services/training_config_service.py` | --from-last-checkpoint could not find final checkpoints | `37494db4` |
| 57 | `train_trading_agent.py` | Trials of a sweep overwrote each other's checkpoints and results | `4eb37e01` |
| 58 | `train_trading_agent.py` | Ctrl-C during training started the next trial | `4eb37e01` |
| 59 | `pipeline/experiment_runner.py` | Ctrl-C during the final evaluation started the next trial | `0391ab49` |
| 60 | `pipeline/evaluation.py` | Ctrl-C during the statistical tests started the next trial | `54eb26c1` |
| 61 | `trainers/training_loop.py` | Training could not run from the MCP server's worker threads | `fec14884` |
| 62 | `evaluation/statistical_benchmarks.py` | The random baseline failed in worker threads for the same reason | `2c10c492` |
| 63 | `masters_thesis/experiments.py` | thesis-experiments --verbose broke validation and evaluation | `5d974145` |
| 64 | `masters_thesis/experiments.py` | Guardrails checked the bare scenario, not the overridden config that was trained | `5d974145` |
| 65 | `cli.py` | validate guardrails passed configs that do not load | `ede7dc7b` |
| 66 | `config.py` | Misspelt top-level and benchmark keys were ignored | `16a0ce1a` |
| 67 | `scripts/export_eval_to_thesis.py` | Plots could come from another scenario; three snapshots got the same ones | `f4ec1275` |
| 68 | `scripts/export_all_to_thesis.py` | Failed exports were reported as success | `f4ec1275` |
| 69 | `scripts/export_eval_to_thesis.py` | A refused benchmark table left a half-updated snapshot and blocked runs with valid metrics | `b2253e74` |
| 70 | `scripts/export_eval_to_thesis.py` | The published training budget was the longest run in the directory, not the evaluated one | `54eb26c1` |
| 71 | `evaluation/results_io.py` | H1, H2, H4 and H5 reports did not find runs started with cli.py train | `54eb26c1` |
| 72 | `configs/h1_performance.yaml`, `cli/commands/collect_results_command.py` | The random benchmark was missing because of a wrong name | `5d974145` |
| 73 | `feature_research/service.py` | Sampling by timestamp turned 20,000 rows into 30,534 | `c8139d88` |
| 74 | `cli/commands/peek_command.py` | peek --corr matched features with the wrong rows (-0.003 instead of 1) | `ede7dc7b` |
| 75 | `cli/commands/scenarios_command.py` | scenarios --delete matched file names: "train" hit every scenario | `ede7dc7b` |
| 76 | `data_fetchers/stock_fetcher.py` | "5m" bars were five months long | `1cfc8d94` |
| 77 | `data_fetchers/stock_fetcher.py` | Bars from book data included resting orders | `1cfc8d94` |
| 78 | `data_fetchers/stock_fetcher.py` | Empty bars repeated the previous bar's high and low | `1cfc8d94` |
| 79 | `envs/builder.py` | SAC was accepted on discrete backends and always took the first position | `8720beb4` |
| 80 | `evaluation/evaluator.py` | gym_anytrading benchmarks started before the agent could trade: beta 0.13 for an always-long agent | `8720beb4` |
| 81 | `evaluation/evaluator.py` | Runs with a Sharpe reward on gym_anytrading had no returns or metrics | `8720beb4` |
| 82 | `evaluation/evaluator.py` | With action_every_n_steps, reported positions were never held (turnover 0.669 instead of 0.080) | `8720beb4` |
| 83 | `cli/commands/evaluate_command.py` | Evaluating the random policy ignored the seed | `8720beb4` |
| 84 | `data/preparation.py` | A shared cache could serve another symbol's validation data | `ccf9dab5` |
| 85 | `data/preparation.py` | Only one symbol's scaler statistics were saved and then used for all symbols | `ccf9dab5` |
| 86 | `features/pipeline.py` | Rolling and global scalers could not be restored from a checkpoint | `ccf9dab5` |
| 87 | `features/column_features.py` | Differences of unsigned book sizes wrapped: -18 became 4.29e9 | `ccf9dab5` |
| 88 | `cli/services/config_validation_service.py`, `cli/commands/evaluate_command.py` | Feature groups were honoured only by data preparation | `ccf9dab5` |
| 89 | `pipeline/evaluation.py` | Per-symbol evaluation after training failed for every symbol on order-book data | `ccf9dab5` |
| 90 | `data_generator/_generator.py` | `data generate --end-date` stopped at midnight and dropped that day's intraday rows | `bc050405` |

## Low (37)

| # | Where | What was wrong | Fixed in |
| --- | --- | --- | --- |
| 91 | `evaluation/metrics.py` | Omega compared per-step returns with a per-bar risk-free rate (dormant at zero) | `40f10ecf` |
| 92 | `evaluation/metrics.py` | Round-off losses produced a Sortino ratio of 2.6e12 | `ca49444b` |
| 93 | `evaluation/metric_meta.py` | Drawdown lengths counted in steps were labelled as bars | `7c0dd71a` |
| 94 | `trainers/base.py` | The episode counter stopped after a resume, so a second resume reused numbers | `fec14884` |
| 95 | `pipeline/checkpoint.py` | Resuming crashed when the tracking URI differed from the checkpoint's | `fec14884` |
| 96 | `trainers/ppo.py` | PPO crashed with a zero entropy weight | `719d2c4d` |
| 97 | `trainers/ppo.py` | The continuous PPO policy plot was always empty | `48f3c2c5` |
| 98 | `trainers/ppo.py` | The discrete PPO policy plot failed or executed only the first position | `48f3c2c5` |
| 99 | `callbacks/mlflow_callback.py` | The saturation rate was always 1 for continuous policies | `29b23f21` |
| 100 | `callbacks/artifacts_evaluation.py` | The final portfolio value was logged again at step 0 | `29b23f21` |
| 101 | `pipeline/evaluation.py` | The rollout progress callback took the wrong number of arguments | `ca49444b` |
| 102 | `config_guardrails_checks.py` | The frictionless guardrail ignored latency given in microseconds | `16a0ce1a` |
| 103 | `cli/commands/artifacts_command.py` | artifacts --delete stopped at the first experiment without a match | `ede7dc7b` |
| 104 | `cli/commands/data_generator_command.py` | data generate crashed on scenario directories | `ede7dc7b` |
| 105 | `cli.py` | train ignored --clear-cache | `ede7dc7b` |
| 106 | `cli.py` | train --mlflow-run-id did nothing | `ede7dc7b` |
| 107 | `cli/commands/peek_command.py` | peek looked for checkpoints in the old directory | `5d974145` |
| 108 | `mcp_server/support.py` | An MCP purge waited for keyboard confirmation that cannot come | `5d974145` |
| 109 | `scripts/export_eval_to_thesis.py` | -Infinity in a result broke the export | `f4ec1275` |
| 110 | `data_fetchers/download_tracker.py` | A deleted download was still skipped for 24 hours | `1cfc8d94` |
| 111 | `scripts/validate_per_symbol.py` | The script crashed on streaming training splits | `1cfc8d94` |
| 112 | `data_generator/_generator.py` | Setting a log level crashed the data generator | `1cfc8d94` |
| 113 | `data_generator/_sine.py` | Synthetic buyers traded at the bid and sellers at the ask | `1cfc8d94` |
| 114 | `order_book.py` | The module could not be imported because of an undeclared dependency | `82780657` |
| 115 | `data/hft.py` | A split inside a burst of equal timestamps was rejected | `ccf9dab5` |
| 116 | `data/validation.py` | filter_lob_levels above 5 was rejected | `ccf9dab5` |
| 117 | `features/lob_flow_features.py` | inter_event_time rounds gaps to 256 ns | open |
| 118 | `cli/commands/feature_research_command.py` | Research overrides failed together with a scenario | `7257dbf8` |
| 119 | `feature_research/service.py`, `features/selector.py` | Features that differ by a constant were both selected | `7257dbf8` |
| 120 | `feature_research/service.py` | A missing validation IC was shown as zero | `7257dbf8` |
| 121 | `data_fetchers/download_tracker.py` | Parallel downloads were reported as failed although the data was saved | `7257dbf8` |
| 122 | `data_fetchers/stock_fetcher.py` | One-minute bars were saved as hourly ones | `7257dbf8` |
| 123 | `scripts/fetch_stocks.py` | Jobs without an end date downloaded again every time | `7257dbf8` |
| 124 | `cli/commands/data_generator_command.py` | data generate ignored the bar frequency | `7257dbf8` |
| 125 | `cli/commands/data_generator_command.py` | It ignored the configured file name | `7257dbf8` |
| 126 | `cli/commands/data_generator_command.py` | It rejected the shipped mean-reversion and order-book patterns | `7257dbf8` |
| 127 | `cli/commands/data_generator_command.py` | It joined an output path to the default folder twice | `7257dbf8` |
