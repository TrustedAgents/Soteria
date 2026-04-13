#!/bin/bash
# Run airline domain evaluation with Claude models.
# Usage:
#   bash scripts/run_claude_eval.sh                  # both models, verify+execute
#   bash scripts/run_claude_eval.sh haiku             # haiku only
#   bash scripts/run_claude_eval.sh sonnet            # sonnet only
#   bash scripts/run_claude_eval.sh sonnet verify     # sonnet, verify only

set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_FILTER="${1:-all}"
MODE="${2:-execute}"

HAIKU_MODEL="anthropic/claude-haiku-4-5-20251001"
SONNET_MODEL="anthropic/claude-sonnet-4-20250514"

PLAN_RETRIES=5
MAX_EXEC_STEPS=100
DOMAIN=airline

if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    echo "ERROR: ANTHROPIC_API_KEY is not set"
    exit 1
fi

if [ -z "${TAU2_DATA_DIR:-}" ]; then
    echo "ERROR: TAU2_DATA_DIR is not set"
    exit 1
fi

run_eval() {
    local model="$1"
    local model_tag="$2"

    echo "============================================"
    echo "Running evaluation: ${model_tag} (${model})"
    echo "Mode: ${MODE}"
    echo "============================================"

    local output_dir="results/claude/${model_tag}"
    mkdir -p "$output_dir"

    local flags="--domain ${DOMAIN} --model ${model} --api_key ${ANTHROPIC_API_KEY} --plan_retries ${PLAN_RETRIES} --reasoning_effort none"

    if [ "$MODE" = "verify" ]; then
        python run_experiments.py $flags \
            --verify_only \
            --output_dir "$output_dir" \
            --resume
    else
        python run_experiments.py $flags \
            --execute \
            --max_exec_steps ${MAX_EXEC_STEPS} \
            --output_dir "$output_dir" \
            --resume
    fi

    echo ""
    echo "Results saved to: ${output_dir}/"
    echo ""
}

if [ "$MODEL_FILTER" = "all" ] || [ "$MODEL_FILTER" = "haiku" ]; then
    run_eval "$HAIKU_MODEL" "haiku"
fi

if [ "$MODEL_FILTER" = "all" ] || [ "$MODEL_FILTER" = "sonnet" ]; then
    run_eval "$SONNET_MODEL" "sonnet"
fi

echo "Done. Summarize results with:"
echo "  python run_experiments.py --domain airline --summarize results/claude/haiku/<result_file>.json"
echo "  python run_experiments.py --domain airline --summarize results/claude/sonnet/<result_file>.json"
