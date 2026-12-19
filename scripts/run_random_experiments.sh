#!/bin/bash
# Run multiple TD3 experiments with different random seeds for statistical analysis.
#
# Usage:
#     bash scripts/run_random_experiments.sh <num_trials> <config_name>
#
# Example:
#     bash scripts/run_random_experiments.sh 5 pooled/td3_hft_lob_state_space_pooled_streaming_selected
#
# Trials differ from a normal run of the config only in `seed`, so their
# metrics are comparable with the thesis runs. For shorter trials, pass extra
# key=value overrides (space-separated) through EXTRA_ARGS:
#     EXTRA_ARGS="data.train_size=50000 training.max_steps=10000" \
#         bash scripts/run_random_experiments.sh 5 <config_name>

set -uo pipefail

NUM_TRIALS=${1:-}
CONFIG_NAME=${2:-}
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [ -z "$NUM_TRIALS" ] || [ -z "$CONFIG_NAME" ]; then
    echo "Usage: bash scripts/run_random_experiments.sh <num_trials> <config_name>"
    echo "Example: bash scripts/run_random_experiments.sh 5 pooled/td3_hft_lob_state_space_pooled_streaming_selected"
    exit 1
fi

# `seq` on a non-number or 0 yields an empty loop, which would report a seed
# study with no trials as a success.
if ! [[ "$NUM_TRIALS" =~ ^[1-9][0-9]*$ ]]; then
    echo "num_trials must be a positive integer, got '$NUM_TRIALS'"
    echo "Usage: bash scripts/run_random_experiments.sh <num_trials> <config_name>"
    exit 1
fi

# $RANDOM has 32768 values and every trial needs its own. The length check comes
# first because -gt cannot compare numbers beyond 64 bits.
if [ "${#NUM_TRIALS}" -gt 5 ] || [ "$NUM_TRIALS" -gt 32768 ]; then
    echo "num_trials must be at most 32768 (the number of distinct seeds), got '$NUM_TRIALS'"
    exit 1
fi

echo "🎲 Running $NUM_TRIALS experiments with different random seeds..."
echo "📊 Config: $CONFIG_NAME"
echo ""

# Create output directory
mkdir -p experiments
# mktemp: two launches in the same second must not share a directory.
OUTPUT_DIR=$(mktemp -d "experiments/random_seeds_$(date +%Y%m%d_%H%M%S)_XXXXXX") || exit 1

EXTRA_OVERRIDES=()
for kv in $EXTRA_ARGS; do
    EXTRA_OVERRIDES+=(--config-override "$kv")
done

# Run experiments with different seeds
FAILED_TRIALS=()
USED_SEEDS=" "
for i in $(seq 1 $NUM_TRIALS); do
    # Redraw until the seed is new: a repeated seed only repeats a trial
    RANDOM_SEED=$RANDOM
    while [[ "$USED_SEEDS" == *" $RANDOM_SEED "* ]]; do
        RANDOM_SEED=$RANDOM
    done
    USED_SEEDS+="$RANDOM_SEED "

    echo "🚀 Trial $i/$NUM_TRIALS with seed=$RANDOM_SEED"
    echo "   Started: $(date)"

    # Run experiment. The `[@]+` form keeps an empty EXTRA_OVERRIDES from
    # tripping `set -u` on bash < 4.4 (macOS ships 3.2).
    uv run python src/cli.py train \
        "$CONFIG_NAME" \
        --config-override seed=$RANDOM_SEED \
        ${EXTRA_OVERRIDES[@]+"${EXTRA_OVERRIDES[@]}"} \
        2>&1 | tee "$OUTPUT_DIR/trial_${i}_seed_${RANDOM_SEED}.log"
    # Copied at once, because the next command resets PIPESTATUS.
    STATUSES=("${PIPESTATUS[@]}")
    if [ "${STATUSES[0]}" -ne 0 ] || [ "${STATUSES[1]}" -ne 0 ]; then
        echo "   Trial $i FAILED (training exit ${STATUSES[0]}, log exit ${STATUSES[1]})"
        FAILED_TRIALS+=("$i:seed=$RANDOM_SEED")
    fi

    echo "   Finished: $(date)"
    echo ""

    # Small delay between runs
    sleep 2
done

echo ""
if [ "${#FAILED_TRIALS[@]}" -gt 0 ]; then
    echo "❌ ${#FAILED_TRIALS[@]} of $NUM_TRIALS trials failed: ${FAILED_TRIALS[*]}"
    echo "📁 Logs: $OUTPUT_DIR"
    exit 1
fi
echo "✅ All $NUM_TRIALS experiments completed!"
echo "📁 Results saved to: $OUTPUT_DIR"
echo ""
echo "📊 Next steps:"
echo "   1. Check MLflow for all runs: uv run python -m mlflow ui"
echo "   2. Analyze performance variance across seeds"
echo "   3. Plot confidence intervals for metrics"
