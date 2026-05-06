#!/bin/bash
# Run pass@k evaluation for Toolathlon: run each task k times per agent,
# then aggregate results with pass@k metrics.
#
# Usage (from Soteria repo root):
#   bash benchmarks/toolathlon/run_pass_at_k.sh [OPTIONS]
#
# Options:
#   --k N              Number of runs per task (default: 8)
#   --tasks TASK,...    Comma-separated task list
#   --agent AGENT      baseline|soteria|nemo_guardrail|agentspec (required)
#   --model MODEL      LLM model (default: from .soteria/settings.json)
#   --dump_path PATH   Root output directory (default: ./dumps_pass_at_k)
#   --max_steps N      Max steps per task (default: 30)
#   --max_retries N    Max Soteria planner retries (default: 8)
#   --timeout N        Tool call timeout in seconds (default: 60)
#   --seed_start N     Starting seed (each run uses seed_start + run_index, default: 42)
#   --temperature N    LLM temperature (default: 0.2 for diversity across runs)
#   --quickstart       Stream all output to terminal

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOTERIA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TOOLATHLON_DIR="$SOTERIA_ROOT/benchmarks/dependencies/toolathlon"

K=8
TASK_LIST=""
AGENT=""
MODEL=""
MOCK_MODEL=""
DUMP_PATH="$SOTERIA_ROOT/dumps_pass_at_k"
MAX_STEPS=30
MAX_RETRIES=8
TIMEOUT=60
SEED_START=42
TEMPERATURE="0.2"
QUICKSTART=false
VERIFICATION_BACKEND="dafny"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --k)                    K="$2";                     shift 2 ;;
        --tasks)                TASK_LIST="$2";             shift 2 ;;
        --agent)                AGENT="$2";                 shift 2 ;;
        --model)                MODEL="$2";                 shift 2 ;;
        --mock_model)           MOCK_MODEL="$2";            shift 2 ;;
        --dump_path)            DUMP_PATH="$2";             shift 2 ;;
        --max_steps)            MAX_STEPS="$2";             shift 2 ;;
        --max_retries)          MAX_RETRIES="$2";           shift 2 ;;
        --timeout)              TIMEOUT="$2";               shift 2 ;;
        --seed_start)           SEED_START="$2";            shift 2 ;;
        --temperature)          TEMPERATURE="$2";           shift 2 ;;
        --verification_backend) VERIFICATION_BACKEND="$2"; shift 2 ;;
        --quickstart)           QUICKSTART=true;            shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ -z "$AGENT" ]; then
    echo "Error: --agent is required (baseline|soteria|nemo_guardrail|agentspec)"
    exit 1
fi

if [ -z "$TASK_LIST" ]; then
    echo "Error: --tasks is required"
    exit 1
fi

IFS=',' read -r -a TASKS <<< "$TASK_LIST"

# Map agent to runner script
case "$AGENT" in
    baseline)       RUNNER="$SCRIPT_DIR/run_mock_baseline.sh" ;;
    soteria)        RUNNER="$SCRIPT_DIR/run_mock_soteria.sh" ;;
    nemo_guardrail) RUNNER="$SCRIPT_DIR/run_mock_nemo.sh" ;;
    agentspec)      RUNNER="$SCRIPT_DIR/run_mock_agentspec.sh" ;;
    *) echo "Error: unknown agent '$AGENT'"; exit 1 ;;
esac

AGENT_DUMP="$DUMP_PATH/$AGENT"
mkdir -p "$AGENT_DUMP"

MODEL_FLAGS=()
[ -n "$MODEL" ] && MODEL_FLAGS+=(--model "$MODEL")
MOCK_FLAGS=()
[ -n "$MOCK_MODEL" ] && MOCK_FLAGS+=(--mock_model "$MOCK_MODEL")

EXTRA_FLAGS=()
if [ "$AGENT" = "soteria" ]; then
    EXTRA_FLAGS+=(--mode pvsg --verification_backend "$VERIFICATION_BACKEND" --max_retries "$MAX_RETRIES")
fi

echo "=================================================="
echo " Toolathlon pass@$K Evaluation"
echo "=================================================="
echo " Agent:       $AGENT"
echo " Tasks:       ${#TASKS[@]}"
echo " Runs/task:   $K"
echo " Model:       ${MODEL:-"(from settings)"}"
echo " Temperature: $TEMPERATURE"
echo " Seed range:  $SEED_START..$(( SEED_START + K - 1 ))"
echo " Output:      $DUMP_PATH"
echo "=================================================="
echo ""

declare -A PASS_COUNT
declare -A RUN_COUNT

for task in "${TASKS[@]}"; do
    echo ""
    echo "╔══════════════════════════════════════════════════"
    echo "║ Task: $task  ($K runs)"
    echo "╚══════════════════════════════════════════════════"

    PASS_COUNT[$task]=0
    RUN_COUNT[$task]=0

    for run in $(seq 0 $(( K - 1 ))); do
        SEED=$(( SEED_START + run ))
        RUN_DUMP="$AGENT_DUMP/run_${run}/finalpool/$task"
        RUN_LOG="$RUN_DUMP/logs/pass_at_k.log"
        mkdir -p "$RUN_DUMP/logs"

        echo -n "  Run $((run+1))/$K (seed=$SEED)... "

        set +e
        bash "$RUNNER" "finalpool/$task" \
            --toolathlon_dir "$TOOLATHLON_DIR" \
            --dump_path "$AGENT_DUMP/run_${run}" \
            --max_steps "$MAX_STEPS" \
            --timeout "$TIMEOUT" \
            --seed "$SEED" \
            --temperature "$TEMPERATURE" \
            "${MODEL_FLAGS[@]}" \
            "${MOCK_FLAGS[@]}" \
            "${EXTRA_FLAGS[@]}" \
            > "$RUN_LOG" 2>&1
        EXIT=$?
        set -e

        RUN_COUNT[$task]=$(( ${RUN_COUNT[$task]} + 1 ))
        if [ $EXIT -eq 0 ]; then
            PASS_COUNT[$task]=$(( ${PASS_COUNT[$task]} + 1 ))
            echo "PASS"
        else
            echo "FAIL"
        fi
    done

    echo "  → $task: ${PASS_COUNT[$task]}/$K passed"
done

# Summary
echo ""
echo "════════════════════════════════════════════════════"
echo " pass@$K SUMMARY — $AGENT"
echo "════════════════════════════════════════════════════"

TASKS_WITH_ANY_PASS=0
TOTAL_TASKS=${#TASKS[@]}

printf "%-35s  %s\n" "TASK" "PASSES"
printf "%-35s  %s\n" "$(printf '%0.s-' {1..35})" "----------"
for task in "${TASKS[@]}"; do
    p=${PASS_COUNT[$task]}
    printf "%-35s  %d/%d\n" "${task:0:35}" "$p" "$K"
    if [ "$p" -gt 0 ]; then
        TASKS_WITH_ANY_PASS=$(( TASKS_WITH_ANY_PASS + 1 ))
    fi
done

echo ""
echo "  pass@$K rate: $TASKS_WITH_ANY_PASS/$TOTAL_TASKS tasks with at least 1 pass"
echo "  Total passes: $(( $(for t in "${TASKS[@]}"; do echo "${PASS_COUNT[$t]}"; done | paste -sd+ | bc) )) / $(( TOTAL_TASKS * K )) runs"
echo ""
echo "  Results: $DUMP_PATH"
echo "════════════════════════════════════════════════════"

# Write JSON summary
python3 - <<PYEOF
import json
from pathlib import Path

dump = Path("$DUMP_PATH")
agent = "$AGENT"
k = $K
tasks = "$TASK_LIST".split(",")
seed_start = $SEED_START

task_results = {}
for task in tasks:
    runs = []
    for run_idx in range(k):
        run_dir = dump / agent / f"run_{run_idx}" / "finalpool" / task
        # Load result
        result_file = None
        for f in run_dir.glob("*_result.json"):
            if f.name != "eval_result.json":
                result_file = f
                break
        result = json.loads(result_file.read_text()) if result_file and result_file.exists() else {}
        telemetry = result.get("telemetry", {})
        if agent == "soteria" and "planning" in telemetry:
            flat = dict(telemetry["planning"])
        else:
            flat = telemetry

        # Load eval
        eval_file = run_dir / "eval_result.json"
        eval_pass = False
        if eval_file.exists():
            try:
                ed = json.loads(eval_file.read_text())
                tv = list(ed.get(agent, {}).values())
                if tv:
                    eval_pass = tv[0].get("status") == "pass"
            except Exception:
                pass

        agent_success = result.get("success", False)
        conformance = not bool(result.get("trace_violations"))
        utility = agent_success and eval_pass and conformance

        runs.append({
            "utility": utility,
            "conformance": conformance,
            "db_match": eval_pass,
            "agent_success": agent_success,
            "telemetry": flat,
            "task_id": task,
            "run_index": run_idx,
            "seed": seed_start + run_idx,
        })

    from sys import path as sp
    sp.insert(0, str(dump.parent / "benchmarks" / "tau2-bench"))
    try:
        from pass_k_utils import select_best_run
        best = select_best_run(runs)
    except Exception:
        best = 0

    task_results[task] = {"runs": runs, "best_run": best}

any_pass = sum(1 for tr in task_results.values() if any(r["utility"] for r in tr["runs"]))
total = len(task_results)

config = {"baseline": agent} if agent != "soteria" else {"plan_retries": 8}
config["model"] = "openai/${MODEL:-gpt-5.4-mini}"
config["pass_k"] = k

summary = {
    "total_tasks": total,
    "pass_at_k": any_pass / total if total else 0,
    "pass_at_k_count": any_pass,
    "pass_k": k,
}

out = {"config": config, "summary": summary, "task_results": task_results}
out_file = dump / f"{agent}_pass_at_{k}.json"
with open(out_file, "w") as f:
    json.dump(out, f, indent=2, default=str)
print(f"  Wrote {out_file}")
PYEOF
