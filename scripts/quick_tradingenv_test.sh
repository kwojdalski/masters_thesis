#!/bin/bash
# Quick smoke test of the tradingenv backend: trains 200 steps through the CLI
# and fails (non-zero exit) if training fails.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "Testing TradingEnv backend integration..."
echo ""

# A 200-step run trips guardrail WARNs on purpose; log them instead of
# blocking on the interactive prompt (FATAL findings still abort).
uv run python src/cli.py train sine_wave/ppo_no_trend_tradingenv \
    --config-override training.skip_guardrail_prompts=true \
    --config-override training.max_steps=200 \
    --config-override training.eval_interval=100 \
    --config-override training.log_interval=50 \
    --config-override logging.log_dir=output/experiments/tradingenv_quick_test

echo ""
echo "Test complete: tradingenv backend trained 200 steps."
echo "Check output/experiments/tradingenv_quick_test/ for results."
