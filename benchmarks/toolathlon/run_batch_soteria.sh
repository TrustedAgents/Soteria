#!/bin/bash
# Run all (or a filtered subset of) Toolathlon tasks with Soteria using Podman.
#
# Usage (from Soteria repo root):
#   bash benchmarks/toolathlon/run_batch_soteria.sh [OPTIONS]
#
# Options:
#   --toolathlon_dir DIR   Path to Toolathlon repo
#                          (default: benchmarks/dependencies/toolathlon)
#   --tasks_dir DIR        Task pool dir relative to Toolathlon tasks/
#                          (default: finalpool)
#   --dump_path PATH       Output dump directory (default: ./dumps_soteria)
#   --model MODEL          LLM model name (default: anthropic/claude-sonnet-4-20250514)
#   --image IMAGE          Podman image (default: lockon0927/toolathlon-task-image:1016beta)
#   --mode MODE            Soteria mode: pgas or pvsg (default: pgas)
#   --workers N            Parallel workers (default: 1)
#   --filter PATTERN       Only run tasks matching this grep pattern
#   --task_list FILE       File with one task name per line (overrides --filter)
#   --max_steps N          Max Soteria executor steps (default: 100)
#   --max_retries N        Max planner retries (default: 3)
#   --timeout N            MCP call timeout seconds (default: 30)
#   --eval_config FILE     Eval config JSON (default: scripts/formal_run_v0.json)
#   --dry_run              Print tasks that would run, then exit
#   --resume FILE          Skip tasks already in this results JSON

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOTERIA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUN_SINGLE="$SCRIPT_DIR/run_soteria.sh"

# Defaults
TOOLATHLON_DIR="$SOTERIA_ROOT/benchmarks/dependencies/toolathlon"
TASKS_DIR_REL="finalpool"
DUMP_PATH="$SOTERIA_ROOT/dumps_soteria"
MODEL=""   # empty = use default provider from .soteria/settings.json
IMAGE="soteria-toolathlon:arm64"   # ARM64 native build; use lockon0927/toolathlon-task-image:1016beta on x86_64
SOTERIA_MODE="pgas"
WORKERS=1
FILTER=""
TASK_LIST_FILE=""
MAX_STEPS=100
MAX_RETRIES=3
TIMEOUT=30
EVAL_CONFIG="scripts/formal_run_v0.json"
DRY_RUN=false
RESUME_FILE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --toolathlon_dir) TOOLATHLON_DIR="$2"; shift 2 ;;
        --tasks_dir)      TASKS_DIR_REL="$2";  shift 2 ;;
        --dump_path)      DUMP_PATH="$2";       shift 2 ;;
        --model)          MODEL="$2";            shift 2 ;;
        --image)          IMAGE="$2";            shift 2 ;;
        --mode)           SOTERIA_MODE="$2";    shift 2 ;;
        --workers)        WORKERS="$2";         shift 2 ;;
        --filter)         FILTER="$2";          shift 2 ;;
        --task_list)      TASK_LIST_FILE="$2";  shift 2 ;;
        --max_steps)      MAX_STEPS="$2";       shift 2 ;;
        --max_retries)    MAX_RETRIES="$2";     shift 2 ;;
        --timeout)        TIMEOUT="$2";         shift 2 ;;
        --eval_config)    EVAL_CONFIG="$2";     shift 2 ;;
        --dry_run)        DRY_RUN=true;         shift ;;
        --resume)         RESUME_FILE="$2";     shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ ! -d "$TOOLATHLON_DIR" ]; then
    echo "Error: Toolathlon repo not found at: $TOOLATHLON_DIR"
    echo "Run: git submodule update --init benchmarks/dependencies/toolathlon"
    exit 1
fi

TASKS_BASE="$TOOLATHLON_DIR/tasks/$TASKS_DIR_REL"
if [ ! -d "$TASKS_BASE" ]; then
    echo "Error: Tasks directory not found: $TASKS_BASE"
    exit 1
fi

# Build task list
if [ -n "$TASK_LIST_FILE" ]; then
    TASKS=()
    while IFS= read -r line; do
        [ -z "$line" ] && continue
        task="$TASKS_DIR_REL/$line"
        if [ -d "$TOOLATHLON_DIR/tasks/$task" ]; then
            TASKS+=("$task")
        else
            echo "Warning: Task not found, skipping: $task"
        fi
    done < "$TASK_LIST_FILE"
else
    TASKS=()
    while IFS= read -r -d '' dir; do
        task="$TASKS_DIR_REL/$(basename "$dir")"
        TASKS+=("$task")
    done < <(find "$TASKS_BASE" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)

    if [ -n "$FILTER" ]; then
        FILTERED=()
        for t in "${TASKS[@]}"; do
            if echo "$t" | grep -qE "$FILTER"; then
                FILTERED+=("$t")
            fi
        done
        TASKS=("${FILTERED[@]}")
    fi
fi

# Skip already-done tasks when resuming
if [ -n "$RESUME_FILE" ] && [ -f "$RESUME_FILE" ]; then
    DONE_TASKS=$(python3 -c "
import json, sys
with open('$RESUME_FILE') as f:
    data = json.load(f)
tasks = data if isinstance(data, list) else data.get('tasks', [])
for t in tasks:
    tid = t.get('task_id') or t.get('task') or ''
    if tid:
        print(tid)
" 2>/dev/null || true)
    if [ -n "$DONE_TASKS" ]; then
        REMAINING=()
        for t in "${TASKS[@]}"; do
            name=$(basename "$t")
            if ! echo "$DONE_TASKS" | grep -qF "$name"; then
                REMAINING+=("$t")
            fi
        done
        SKIPPED=$(( ${#TASKS[@]} - ${#REMAINING[@]} ))
        TASKS=("${REMAINING[@]}")
        echo "Resume: skipping $SKIPPED already-completed tasks"
    fi
fi

TOTAL=${#TASKS[@]}
echo "=================================================="
echo " Soteria Toolathlon Batch Runner"
echo "=================================================="
echo " Tasks:         $TOTAL"
echo " Mode:          $SOTERIA_MODE"
echo " Model:         ${MODEL:-"(from .soteria/settings.json)"}"
echo " Workers:       $WORKERS"
echo " Output:        $DUMP_PATH"
[ -n "$FILTER" ] && echo " Filter:        $FILTER"
echo "=================================================="

if [ $TOTAL -eq 0 ]; then
    echo "No tasks to run."
    exit 0
fi

if [ "$DRY_RUN" = true ]; then
    echo ""
    echo "Dry run — tasks that would run:"
    for t in "${TASKS[@]}"; do echo "  $t"; done
    exit 0
fi

# Pull image if not present
if ! podman image exists "$IMAGE" 2>/dev/null; then
    echo ""
    echo "Pulling image: $IMAGE"
    podman pull "$IMAGE"
fi

# Shared counters via temp file
RESULTS_FILE="$DUMP_PATH/batch_results_$(date +%Y%m%d_%H%M%S).json"
mkdir -p "$DUMP_PATH"
COUNTER_FILE=$(mktemp)
echo "0 0 0" > "$COUNTER_FILE"  # done passed failed

update_counter() {
    local result="$1"  # pass|fail
    (
        flock 200
        read done passed failed < "$COUNTER_FILE"
        done=$((done + 1))
        if [ "$result" = "pass" ]; then passed=$((passed + 1)); else failed=$((failed + 1)); fi
        echo "$done $passed $failed" > "$COUNTER_FILE"
        echo "  Progress: $done/$TOTAL  passed=$passed  failed=$failed"
    ) 200>"$COUNTER_FILE.lock"
}

run_task() {
    local task="$1"
    local task_name
    task_name=$(basename "$task")
    echo ""
    echo "--- Starting: $task ---"
    set +e
    bash "$RUN_SINGLE" "$task" \
        --toolathlon_dir "$TOOLATHLON_DIR" \
        --dump_path "$DUMP_PATH" \
        --model "$MODEL" \
        --image "$IMAGE" \
        --mode "$SOTERIA_MODE" \
        --max_steps "$MAX_STEPS" \
        --max_retries "$MAX_RETRIES" \
        --timeout "$TIMEOUT" \
        --eval_config "$EVAL_CONFIG"
    local exit_code=$?
    set -e
    if [ $exit_code -eq 0 ]; then
        update_counter pass
        echo "--- PASS: $task_name ---"
    else
        update_counter fail
        echo "--- FAIL: $task_name (exit $exit_code) ---"
    fi
}

export -f run_task update_counter
export RUN_SINGLE TOOLATHLON_DIR DUMP_PATH MODEL IMAGE SOTERIA_MODE \
       MAX_STEPS MAX_RETRIES TIMEOUT EVAL_CONFIG TOTAL COUNTER_FILE

START_TIME=$(date +%s)

if [ "$WORKERS" -gt 1 ]; then
    printf '%s\n' "${TASKS[@]}" | xargs -P "$WORKERS" -I{} bash -c 'run_task "$@"' _ {}
else
    for task in "${TASKS[@]}"; do
        run_task "$task"
    done
fi

END_TIME=$(date +%s)
read DONE PASSED FAILED < "$COUNTER_FILE"
rm -f "$COUNTER_FILE" "$COUNTER_FILE.lock"

ELAPSED=$(( END_TIME - START_TIME ))
echo ""
echo "=================================================="
echo " Batch complete"
echo "=================================================="
echo " Total:   $DONE / $TOTAL"
echo " Passed:  $PASSED"
echo " Failed:  $FAILED"
echo " Time:    ${ELAPSED}s"
echo " Results: $DUMP_PATH"
echo "=================================================="

# Write summary JSON
python3 - <<EOF
import json, os, glob
from pathlib import Path

dump = Path("$DUMP_PATH")
results = []
for result_file in sorted(dump.rglob("*_result.json")):
    try:
        with open(result_file) as f:
            results.append(json.load(f))
    except Exception:
        pass

summary = {
    "total": $TOTAL,
    "passed": $PASSED,
    "failed": $FAILED,
    "elapsed_s": $ELAPSED,
    "mode": "$SOTERIA_MODE",
    "model": "$MODEL",
    "tasks": results,
}
with open("$RESULTS_FILE", "w") as f:
    json.dump(summary, f, indent=2, default=str)
print(f"Summary written to: $RESULTS_FILE")
EOF

[ "$FAILED" -eq 0 ] && exit 0 || exit 1
