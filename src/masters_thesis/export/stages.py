"""The concrete export stages, in the order the snapshot needs them.

Importing this module populates :class:`ThesisExportRegistry`. Each stage
wraps a script that already exists; nothing here reimplements an export, so
the per-artifact logic stays in the script that owns it and this file only
records what that script needs and when it has to run.

Order groups:

* **10 -- run artifacts.** Needs train/evaluate output (results.json under
  EXPERIMENT_OUTPUT_DIR). Writes the
  ``latest_finished/`` snapshot every results table reads.
* **20 -- dataset artifacts.** Each stage needs the data tree it reads
  (memmap shards or raw MBP files). Writes
  ``peek/*``: split sizes, the raw file inventory, feature statistics and
  correlations, the tick break-even table.
* **30 -- figures.** Needs the MLflow store, because the rollout parquets
  live in the artifact directory. Writes downsampled copies under
  ``evaluation_plots*/`` so a CI render -- which has no ``mlruns/`` -- can
  still draw the figures.
* **90 -- derived from the snapshot.** Needs only what the stages above
  wrote, so this is the one group that runs anywhere, CI included. Currently
  the LaTeX value macros.

``export_observation_sample_to_thesis.py`` has no stage: its input is one
hand-picked file written by ``evaluate``, so it is run by hand when the worked
example changes.

Two scripts were deliberately not given stages. ``export_thesis_results.py``
is superseded by ``export_eval_to_thesis.py`` and referenced by nothing, and
``generate_transformed_features_table.py`` printed a markdown table to stdout
for a human to paste into a chapter -- the exact frozen-value pattern the
macro stage exists to remove, and already superseded by the wired
``@tbl-transformed-features``. Both are deleted rather than wrapped.
"""

from __future__ import annotations

from pathlib import Path

from masters_thesis.export.registry import Requirement, Stage, ThesisExportRegistry

_UV = ("uv", "run", "python")


# The scenario whose data and results the thesis reports as its main experiment.
_H1_SCENARIO = "pooled/td3_hft_lob_state_space_pooled_streaming_selected_dsr"


# What the feature stages read (data.memmap_dir of the H1 scenario) and the
# raw files export_tick_breakeven_to_thesis.py opens (its _SYMBOLS/_EVAL_DATE).
_H1_MEMMAP = "data/memmap/pooled_daily_6sym_selected"
_TICK_BREAKEVEN_FILES = tuple(
    f"data/raw/stocks/daily/{sym}/{sym}_2026-03-02_raw_mbp-10_us_hours.parquet"
    for sym in ("AAPL", "AMZN", "AVGO", "META", "MSFT", "TSLA")
)


def _script(name: str, *args: str) -> tuple[str, ...]:
    return (*_UV, f"scripts/{name}", *args)


ThesisExportRegistry.register(
    Stage(
        name="eval",
        description="Per-scenario run snapshot (metrics, hyperparameters, statistical tests)",
        command=_script("export_all_to_thesis.py"),
        # export_eval_to_thesis reads results.json from EXPERIMENT_OUTPUT_DIR
        # and never touches MLflow; gating on MLflow skipped it where results
        # existed and ran it (exporting nothing, reporting ok) where they did not.
        requires=frozenset({Requirement.EXPERIMENT_OUTPUT}),
        order=10,
    )
)

# Order 15. This stage computes nothing: it copies files out of
# reports/peek/<scenario>/, the gitignored scratch that `cli.py data preview
# --export` writes. The scratch also holds correlations.csv and feature_stats.csv,
# but those come from the staging frame, and the feature-correlations and
# feature-stats stages compute the real ones from the memmaps (for the non-dsr
# scenario, so they never land in this scenario's directory). Copying the
# scratch pair here would leave stale, wrongly-sourced tables beside
# splits.json, so peek owns only splits.json and raw_file_inventory.json.
#
# It is only as fresh as the last `data preview --export`, which is not part of
# the pipeline. That is the remaining staleness hole a manifest would surface.
ThesisExportRegistry.register(
    Stage(
        name="peek",
        description="Split sizes, timestamp ranges and the raw file inventory",
        command=_script(
            "export_peek_to_thesis.py",
            _H1_SCENARIO,
            "--files",
            "splits.json",
            "raw_file_inventory.json",
        ),
        requires=frozenset({Requirement.PEEK_SCRATCH}),
        order=15,
        # `data preview --export` names its directory after the scenario leaf.
        peek_dir=Path(_H1_SCENARIO).name,
    )
)

# The appendix reads the raw file inventory from the log-return twin of the H1
# scenario, which is prepared from the same data.
ThesisExportRegistry.register(
    Stage(
        name="peek-inventory",
        description="Raw file inventory behind the appendix table",
        command=_script(
            "export_peek_to_thesis.py",
            _H1_SCENARIO.removesuffix("_dsr"),
            # Not the feature tables: the scratch copies are older than the ones
            # the feature stages compute.
            "--files",
            "raw_file_inventory.json",
        ),
        requires=frozenset({Requirement.PEEK_SCRATCH}),
        order=15,
        peek_dir=Path(_H1_SCENARIO.removesuffix("_dsr")).name,
    )
)

ThesisExportRegistry.register(
    Stage(
        name="feature-stats",
        description="Per-feature distribution statistics",
        command=_script("export_streaming_feature_stats_to_thesis.py"),
        requires=frozenset({Requirement.MEMMAP_DATA}),
        input_paths=(_H1_MEMMAP,),
        order=20,
    )
)

ThesisExportRegistry.register(
    Stage(
        name="feature-correlations",
        description="Feature-return correlations",
        command=_script("export_streaming_feature_correlations_to_thesis.py"),
        requires=frozenset({Requirement.MEMMAP_DATA}),
        input_paths=(_H1_MEMMAP,),
        order=20,
    )
)

ThesisExportRegistry.register(
    Stage(
        name="tick-breakeven",
        description="Tick-size break-even fee per instrument",
        command=_script("export_tick_breakeven_to_thesis.py"),
        requires=frozenset({Requirement.RAW_DATA}),
        input_paths=_TICK_BREAKEVEN_FILES,
        order=20,
    )
)

ThesisExportRegistry.register(
    Stage(
        name="algo-comparison-plots",
        description="Multi-algorithm rollout figures for the results chapter",
        # The results tables report the evaluate --per-symbol AAPL rollouts;
        # without --symbol the script read training's own test/ rollout, a
        # different Random draw from the one the tables describe (#1474).
        command=_script("export_algo_comparison_plots.py", "--symbol", "AAPL"),
        requires=frozenset({Requirement.MLFLOW}),
        mlflow_experiment=_H1_SCENARIO.replace("/", "_"),
        order=30,
    )
)

# The single-policy rollout is the fallback 06-03 uses when the multi-algorithm
# comparison is unavailable, so it is exported for the same H1 experiment the
# results tables report. Unlike the other scripts this one has no default
# experiment, hence the explicit argument.
_H1_EXPERIMENT = _H1_SCENARIO.replace("/", "_")

ThesisExportRegistry.register(
    Stage(
        name="rollout-plots",
        description="Single-policy rollout figures (fallback when the comparison is absent)",
        command=_script(
            "export_rollout_plots_to_thesis.py", "--experiment-name", _H1_EXPERIMENT
        ),
        requires=frozenset({Requirement.MLFLOW}),
        mlflow_experiment=_H1_EXPERIMENT,
        order=30,
    )
)

ThesisExportRegistry.register(
    Stage(
        name="value-macros",
        description="LaTeX macros for the result figures quoted in prose",
        command=_script("generate_thesis_value_macros.py"),
        requires=frozenset({Requirement.SNAPSHOT}),
        order=90,
    )
)
