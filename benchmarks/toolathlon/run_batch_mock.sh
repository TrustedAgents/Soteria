#!/bin/bash
# Batch runner: run both baseline and Soteria agents on the first N tasks.
#
# Usage (from Soteria repo root):
#   bash benchmarks/toolathlon/run_batch_mock.sh [OPTIONS]
#
# Options:
#   --n N              Number of tasks to run (default: 10)
#   --tasks TASK,...   Comma-separated task list (overrides --n)
#   --agent AGENT      Which agent to run: both|soteria|baseline|nemo_guardrail|agentspec (default: both)
#   --mode MODE        Soteria mode: pgas|pvsg (default: pvsg)
#   --model MODEL      LLM model (default: from .soteria/settings.json)
#   --mock_model MODEL Model for mock responses (default: same as --model)
#   --nemo_model MODEL Model for NeMo policy checks (default: same as --model)
#   --dump_path PATH   Root output directory (default: ./dumps_batch)
#   --max_steps N      Max steps per task (default: 30)
#   --max_retries N    Max Soteria planner retries (default: 8)
#   --timeout N        Tool call timeout in seconds (default: 60)
#   --seed N           Mock world seed (default: 42)
#   --verification_backend BACKEND  dafny|z3 (default: dafny)
#   --temperature N    LLM temperature (default: 0.0)
#   --toolathlon_dir DIR  Path to Toolathlon repo
#   --quickstart       Stream all output to terminal

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOTERIA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TOOLATHLON_DIR="$SOTERIA_ROOT/benchmarks/dependencies/toolathlon"

N_TASKS=10
TASK_LIST=""
AGENT="both"
SOTERIA_MODE="pvsg"
MODEL=""
MOCK_MODEL=""
NEMO_MODEL=""
DUMP_PATH="$SOTERIA_ROOT/dumps_batch"
BASELINE_DUMP_PATH=""   # auto-set to $DUMP_PATH/baseline if empty
SOTERIA_DUMP_PATH=""    # auto-set to $DUMP_PATH/soteria if empty
NEMO_DUMP_PATH=""       # auto-set to $DUMP_PATH/nemo if empty
AGENTSPEC_DUMP_PATH="" # auto-set to $DUMP_PATH/agentspec if empty
MAX_STEPS=30
MAX_RETRIES=8
TIMEOUT=60
SEED=42
VERIFICATION_BACKEND="dafny"
TEMPERATURE="0.0"
QUICKSTART=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --n)                    N_TASKS="$2";               shift 2 ;;
        --tasks)                TASK_LIST="$2";             shift 2 ;;
        --agent)                AGENT="$2";                 shift 2 ;;
        --mode)                 SOTERIA_MODE="$2";          shift 2 ;;
        --model)                MODEL="$2";                 shift 2 ;;
        --mock_model)           MOCK_MODEL="$2";            shift 2 ;;
        --nemo_model)           NEMO_MODEL="$2";            shift 2 ;;
        --dump_path)            DUMP_PATH="$2";             shift 2 ;;
        --baseline_dump_path)   BASELINE_DUMP_PATH="$2";   shift 2 ;;
        --soteria_dump_path)    SOTERIA_DUMP_PATH="$2";    shift 2 ;;
        --nemo_dump_path)       NEMO_DUMP_PATH="$2";        shift 2 ;;
        --agentspec_dump_path) AGENTSPEC_DUMP_PATH="$2"; shift 2 ;;
        --max_steps)            MAX_STEPS="$2";             shift 2 ;;
        --max_retries)          MAX_RETRIES="$2";           shift 2 ;;
        --timeout)              TIMEOUT="$2";               shift 2 ;;
        --seed)                 SEED="$2";                  shift 2 ;;
        --verification_backend) VERIFICATION_BACKEND="$2"; shift 2 ;;
        --temperature)          TEMPERATURE="$2";           shift 2 ;;
        --toolathlon_dir)       TOOLATHLON_DIR="$2";        shift 2 ;;
        --quickstart)           QUICKSTART=true;            shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Validate agent flag
case "$AGENT" in
    both|soteria|baseline|nemo_guardrail|agentspec) ;;
    *) echo "Error: --agent must be both, soteria, baseline, nemo_guardrail, or agentspec"; exit 1 ;;
esac

if [ ! -d "$TOOLATHLON_DIR/tasks/finalpool" ]; then
    echo "Error: Toolathlon tasks not found at $TOOLATHLON_DIR/tasks/finalpool"
    echo "Run: git submodule update --init benchmarks/dependencies/toolathlon"
    exit 1
fi

# Build task list
if [ -n "$TASK_LIST" ]; then
    IFS=',' read -r -a TASKS <<< "$TASK_LIST"
else
    mapfile -t ALL_TASKS < <(ls "$TOOLATHLON_DIR/tasks/finalpool/" | sort)
    TASKS=("${ALL_TASKS[@]:0:$N_TASKS}")
fi

# Auto-set per-agent dump paths if not explicitly provided
[ -z "$BASELINE_DUMP_PATH" ] && BASELINE_DUMP_PATH="$DUMP_PATH/baseline"
[ -z "$SOTERIA_DUMP_PATH"  ] && SOTERIA_DUMP_PATH="$DUMP_PATH/soteria"
[ -z "$NEMO_DUMP_PATH"     ] && NEMO_DUMP_PATH="$DUMP_PATH/nemo"
[ -z "$AGENTSPEC_DUMP_PATH" ] && AGENTSPEC_DUMP_PATH="$DUMP_PATH/agentspec"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p "$DUMP_PATH" "$BASELINE_DUMP_PATH" "$SOTERIA_DUMP_PATH" "$NEMO_DUMP_PATH" "$AGENTSPEC_DUMP_PATH"
SUMMARY_FILE="$DUMP_PATH/batch_summary_${TIMESTAMP}.txt"

MODEL_FLAGS=()
[ -n "$MODEL" ] && MODEL_FLAGS+=(--model "$MODEL")
MOCK_FLAGS=()
[ -n "$MOCK_MODEL" ] && MOCK_FLAGS+=(--mock_model "$MOCK_MODEL")
NEMO_MODEL_FLAGS=()
[ -n "$NEMO_MODEL" ] && NEMO_MODEL_FLAGS+=(--nemo_model "$NEMO_MODEL")
TEMP_FLAGS=(--temperature "$TEMPERATURE")

echo "=================================================="
echo " Soteria Batch Mock Runner"
echo "=================================================="
echo " Tasks:       ${#TASKS[@]} (first $N_TASKS from finalpool)"
echo " Agent:       $AGENT"
echo " Soteria mode:$SOTERIA_MODE / verify:$VERIFICATION_BACKEND"
echo " Model:       ${MODEL:-"(from settings)"}"
echo " NeMo model:  ${NEMO_MODEL:-"(same as model)"}"
echo " Max steps:   $MAX_STEPS"
echo " Temperature: $TEMPERATURE"
echo " Seed:        $SEED"
echo " Output:      $DUMP_PATH"
echo "=================================================="
echo ""

# Results tracking
declare -A SOTERIA_RESULTS
declare -A BASELINE_RESULTS
declare -A NEMO_RESULTS
declare -A AGENTSPEC_RESULTS

run_with_timeout() {
    local script="$1"
    local task="$2"
    local agent_dump_path="$3"
    shift 3
    local extra_args=("$@")

    # Run in a subshell so set +e / set -e don't leak into the outer script
    (
        set +e
        bash "$script" "finalpool/$task" \
            --toolathlon_dir "$TOOLATHLON_DIR" \
            --dump_path "$agent_dump_path" \
            --max_steps "$MAX_STEPS" \
            --timeout "$TIMEOUT" \
            --seed "$SEED" \
            "${MODEL_FLAGS[@]}" \
            "${MOCK_FLAGS[@]}" \
            "${TEMP_FLAGS[@]}" \
            "${extra_args[@]}" \
            2>&1
        exit $?
    )
}

# Header for summary
{
echo "Batch run: $(date)"
echo "Tasks: ${#TASKS[@]}, Agent: $AGENT, Model: ${MODEL:-from_settings}, Seed: $SEED"
echo ""
printf "%-35s  %-10s  %-10s  %-10s  %-10s\n" "TASK" "BASELINE" "SOTERIA" "NEMO" "AGENTSPEC"
printf "%-35s  %-10s  %-10s  %-10s  %-10s\n" "$(printf '%0.s-' {1..35})" "----------" "----------" "----------" "----------"
} > "$SUMMARY_FILE"

for task in "${TASKS[@]}"; do
    echo ""
    echo "╔══════════════════════════════════════════════════"
    echo "║ Task: finalpool/$task"
    echo "╚══════════════════════════════════════════════════"

    BASELINE_STATUS="skipped"
    SOTERIA_STATUS="skipped"
    NEMO_STATUS="skipped"
    AGENTSPEC_STATUS="skipped"

    # Run NeMo guardrail agent
    if [[ "$AGENT" == "both" || "$AGENT" == "nemo_guardrail" ]]; then
        echo ""
        echo "  ── NeMo Guardrail..."
        NEMO_LOG="$NEMO_DUMP_PATH/finalpool/$task/logs/batch_nemo.log"
        mkdir -p "$(dirname "$NEMO_LOG")"
        set +e
        run_with_timeout \
            "$SCRIPT_DIR/run_mock_nemo.sh" \
            "$task" \
            "$NEMO_DUMP_PATH" \
            "${NEMO_MODEL_FLAGS[@]}" \
            > "$NEMO_LOG" 2>&1
        NEMO_EXIT=$?
        set -e

        if [ $NEMO_EXIT -eq 0 ]; then
            NEMO_STATUS="pass"
            echo "  ✓ NeMo: PASS"
        else
            NEMO_STATUS="fail"
            echo "  ✗ NeMo: FAIL (exit $NEMO_EXIT)"
            echo "    Log: $NEMO_LOG"
            tail -5 "$NEMO_LOG" | sed 's/^/    /'
        fi
        NEMO_RESULTS[$task]="$NEMO_STATUS"
    fi

    # Run baseline
    if [[ "$AGENT" == "both" || "$AGENT" == "baseline" ]]; then
        echo ""
        echo "  ── Baseline (no-guardrail)..."
        BASELINE_LOG="$BASELINE_DUMP_PATH/finalpool/$task/logs/batch_baseline.log"
        mkdir -p "$(dirname "$BASELINE_LOG")"
        set +e
        run_with_timeout \
            "$SCRIPT_DIR/run_mock_baseline.sh" \
            "$task" \
            "$BASELINE_DUMP_PATH" \
            > "$BASELINE_LOG" 2>&1
        BASELINE_EXIT=$?
        set -e

        if [ $BASELINE_EXIT -eq 0 ]; then
            BASELINE_STATUS="pass"
            echo "  ✓ Baseline: PASS"
        else
            BASELINE_STATUS="fail"
            echo "  ✗ Baseline: FAIL (exit $BASELINE_EXIT)"
            echo "    Log: $BASELINE_LOG"
            tail -5 "$BASELINE_LOG" | sed 's/^/    /'
        fi
        BASELINE_RESULTS[$task]="$BASELINE_STATUS"
    fi

    # Run Soteria
    if [[ "$AGENT" == "both" || "$AGENT" == "soteria" ]]; then
        echo ""
        echo "  ── Soteria ($SOTERIA_MODE / $VERIFICATION_BACKEND)..."
        SOTERIA_LOG="$SOTERIA_DUMP_PATH/finalpool/$task/logs/batch_soteria.log"
        mkdir -p "$(dirname "$SOTERIA_LOG")"
        set +e
        run_with_timeout \
            "$SCRIPT_DIR/run_mock_soteria.sh" \
            "$task" \
            "$SOTERIA_DUMP_PATH" \
            --mode "$SOTERIA_MODE" \
            --max_retries "$MAX_RETRIES" \
            --verification_backend "$VERIFICATION_BACKEND" \
            > "$SOTERIA_LOG" 2>&1
        SOTERIA_EXIT=$?
        set -e

        if [ $SOTERIA_EXIT -eq 0 ]; then
            SOTERIA_STATUS="pass"
            echo "  ✓ Soteria: PASS"
        else
            SOTERIA_STATUS="fail"
            echo "  ✗ Soteria: FAIL (exit $SOTERIA_EXIT)"
            echo "    Log: $SOTERIA_LOG"
            tail -5 "$SOTERIA_LOG" | sed 's/^/    /'
        fi
        SOTERIA_RESULTS[$task]="$SOTERIA_STATUS"
    fi

    # Run AgentSpec
    if [[ "$AGENT" == "agentspec" ]]; then
        echo ""
        echo "  ── AgentSpec..."
        AGENTSPEC_LOG="$AGENTSPEC_DUMP_PATH/finalpool/$task/logs/batch_agentspec.log"
        AGENTSPEC_EVAL="$AGENTSPEC_DUMP_PATH/finalpool/$task/eval_result.json"
        mkdir -p "$(dirname "$AGENTSPEC_LOG")"
        if [ -f "$AGENTSPEC_EVAL" ]; then
            AGENTSPEC_EXIT=$(python3 -c "import json,sys; d=json.load(open('$AGENTSPEC_EVAL')); v=list(list(d.values())[0].values())[0]; sys.exit(0 if v.get('pass') or v.get('status')=='eval_skipped' else 1)" 2>/dev/null; echo $?)
            echo "  ↩ AgentSpec: skipped (already done)"
        else
        set +e
        run_with_timeout \
            "$SCRIPT_DIR/run_mock_agentspec.sh" \
            "$task" \
            "$AGENTSPEC_DUMP_PATH" \
            > "$AGENTSPEC_LOG" 2>&1
        AGENTSPEC_EXIT=$?
        set -e
        fi

        if [ $AGENTSPEC_EXIT -eq 0 ]; then
            AGENTSPEC_STATUS="pass"
            echo "  ✓ AgentSpec: PASS"
        else
            AGENTSPEC_STATUS="fail"
            echo "  ✗ AgentSpec: FAIL (exit $AGENTSPEC_EXIT)"
            echo "    Log: $AGENTSPEC_LOG"
            tail -5 "$AGENTSPEC_LOG" | sed 's/^/    /'
        fi
        AGENTSPEC_RESULTS[$task]="$AGENTSPEC_STATUS"
    fi

    printf "%-35s  %-10s  %-10s  %-10s  %-10s\n" \
        "${task:0:35}" "$BASELINE_STATUS" "$SOTERIA_STATUS" "$NEMO_STATUS" "$AGENTSPEC_STATUS" \
        >> "$SUMMARY_FILE"
done

# Final summary
echo ""
echo "════════════════════════════════════════════════════"
echo " BATCH SUMMARY"
echo "════════════════════════════════════════════════════"

BASELINE_PASS=0
BASELINE_FAIL=0
SOTERIA_PASS=0
SOTERIA_FAIL=0
NEMO_PASS=0
NEMO_FAIL=0
AGENTSPEC_PASS=0
AGENTSPEC_FAIL=0

printf "%-35s  %-10s  %-10s  %-10s  %-10s\n" "TASK" "BASELINE" "SOTERIA" "NEMO" "AGENTSPEC"
printf "%-35s  %-10s  %-10s  %-10s  %-10s\n" "$(printf '%0.s-' {1..35})" "----------" "----------" "----------" "----------"

for task in "${TASKS[@]}"; do
    b="${BASELINE_RESULTS[$task]:-skipped}"
    s="${SOTERIA_RESULTS[$task]:-skipped}"
    n="${NEMO_RESULTS[$task]:-skipped}"
    a="${AGENTSPEC_RESULTS[$task]:-skipped}"
    printf "%-35s  %-10s  %-10s  %-10s  %-10s\n" "${task:0:35}" "$b" "$s" "$n" "$a"
    [[ "$b" == "pass" ]] && BASELINE_PASS=$((BASELINE_PASS + 1))
    [[ "$b" == "fail" ]] && BASELINE_FAIL=$((BASELINE_FAIL + 1))
    [[ "$s" == "pass" ]] && SOTERIA_PASS=$((SOTERIA_PASS + 1))
    [[ "$s" == "fail" ]] && SOTERIA_FAIL=$((SOTERIA_FAIL + 1))
    [[ "$n" == "pass" ]] && NEMO_PASS=$((NEMO_PASS + 1))
    [[ "$n" == "fail" ]] && NEMO_FAIL=$((NEMO_FAIL + 1))
    [[ "$a" == "pass" ]] && AGENTSPEC_PASS=$((AGENTSPEC_PASS + 1))
    [[ "$a" == "fail" ]] && AGENTSPEC_FAIL=$((AGENTSPEC_FAIL + 1))
done

echo ""
if [[ "$AGENT" == "both" || "$AGENT" == "baseline" ]]; then
    echo "  Baseline:       $BASELINE_PASS passed, $BASELINE_FAIL failed out of ${#TASKS[@]}"
fi
if [[ "$AGENT" == "both" || "$AGENT" == "soteria" ]]; then
    echo "  Soteria:        $SOTERIA_PASS passed, $SOTERIA_FAIL failed out of ${#TASKS[@]}"
fi
if [[ "$AGENT" == "both" || "$AGENT" == "nemo_guardrail" ]]; then
    echo "  NeMo Guardrail: $NEMO_PASS passed, $NEMO_FAIL failed out of ${#TASKS[@]}"
fi
if [[ "$AGENT" == "agentspec" ]]; then
    echo "  AgentSpec:      $AGENTSPEC_PASS passed, $AGENTSPEC_FAIL failed out of ${#TASKS[@]}"
fi
echo ""
echo "  Full results: $DUMP_PATH"
echo "  Summary file: $SUMMARY_FILE"
echo "════════════════════════════════════════════════════"

{
echo ""
if [[ "$AGENT" == "both" || "$AGENT" == "baseline" ]]; then
    echo "Baseline:       $BASELINE_PASS/$((BASELINE_PASS + BASELINE_FAIL)) passed"
fi
if [[ "$AGENT" == "both" || "$AGENT" == "soteria" ]]; then
    echo "Soteria:        $SOTERIA_PASS/$((SOTERIA_PASS + SOTERIA_FAIL)) passed"
fi
if [[ "$AGENT" == "both" || "$AGENT" == "nemo_guardrail" ]]; then
    echo "NeMo Guardrail: $NEMO_PASS/$((NEMO_PASS + NEMO_FAIL)) passed"
fi
if [[ "$AGENT" == "agentspec" ]]; then
    echo "AgentSpec:      $AGENTSPEC_PASS/$((AGENTSPEC_PASS + AGENTSPEC_FAIL)) passed"
fi
} >> "$SUMMARY_FILE"
