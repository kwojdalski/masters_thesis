#!/bin/bash
# Run all scenarios with specified trials

set -e

TRIALS=1
FILTER=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --trials)
            TRIALS="$2"
            shift 2
            ;;
        --filter)
            FILTER="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--trials N] [--filter PATTERN]"
            echo "  --trials N        Number of trials per scenario (default: 1)"
            echo "  --filter PATTERN  Only run scenarios matching grep pattern"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Discovered, not listed, so a new scenario cannot be left out. A read loop
# because macOS bash 3.2 has no mapfile.
SCENARIOS_ROOT="$(cd "$(dirname "$0")/../src/configs/scenarios" && pwd)"
ALL_SCENARIOS=()
while IFS= read -r train_yaml; do
    scenario="${train_yaml#"$SCENARIOS_ROOT"/}"
    ALL_SCENARIOS+=("${scenario%/train.yaml}")
done < <(find "$SCENARIOS_ROOT" -mindepth 2 -name train.yaml | LC_ALL=C sort)

if [[ -n "$FILTER" ]]; then
    SCENARIOS=()
    for scenario in "${ALL_SCENARIOS[@]}"; do
        if echo "$scenario" | grep -q -- "$FILTER"; then
            SCENARIOS+=("$scenario")
        fi
    done
    echo "Running filtered scenarios (pattern: '$FILTER') with $TRIALS trials each..."
else
    SCENARIOS=("${ALL_SCENARIOS[@]}")
    echo "Running all scenarios with $TRIALS trials each..."
fi

if [[ ${#SCENARIOS[@]} -eq 0 ]]; then
    echo "No scenarios match filter pattern: '$FILTER'"
    exit 1
fi

FAILED_SCENARIOS=()

for scenario in "${SCENARIOS[@]}"; do
    echo "Running scenario: $scenario"
    # Unattended batch: log guardrail WARNs rather than waiting at the prompt
    # (FATAL findings still fail the scenario).
    if ! uv run python src/cli.py train "$scenario" --trials "$TRIALS" \
        --config-override training.skip_guardrail_prompts=true; then
        echo "ERROR: Scenario $scenario failed!"
        FAILED_SCENARIOS+=("$scenario")
        continue
    fi
    echo "Scenario $scenario completed successfully"
done

echo ""
if [ ${#FAILED_SCENARIOS[@]} -eq 0 ]; then
    echo "All scenarios completed successfully."
else
    echo "Failed scenarios: ${FAILED_SCENARIOS[*]}"
    exit 1
fi
