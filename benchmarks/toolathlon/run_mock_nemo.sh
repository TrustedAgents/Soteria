#!/bin/bash
# Run a single Toolathlon task with the NeMo Guardrails baseline agent + LLM mock gateway.
#
# Mirrors run_mock_baseline.sh — same gateway, same workspace seeding,
# but uses nemo_guardrail_agent.py and adds a NeMo policy check on
# state-changing tool calls.
#
# Usage (from Soteria repo root):
#   bash benchmarks/toolathlon/run_mock_nemo.sh <task> [OPTIONS]
#
# Required:
#   task                Task path relative to tasks/ (e.g., finalpool/arrange-workspace)
#
# Options:
#   --toolathlon_dir DIR   Path to Toolathlon repo (default: benchmarks/dependencies/toolathlon)
#   --dump_path PATH       Output directory (default: ./dumps_mock_nemo)
#   --model MODEL          LLM model (default: from .soteria/settings.json)
#   --nemo_model MODEL     Model used for NeMo policy checks (default: same as --model)
#   --mock_model MODEL     Model for mock gateway responses (default: same as --model)
#   --gateway_port PORT    Auto-select if omitted
#   --max_steps N          Max agent steps (default: 50)
#   --timeout N            Tool call timeout in seconds (default: 60)
#   --seed N               Mock world seed (default: 42)
#   --workspace DIR        Workspace directory (default: <dump_path>/workspace)
#   --temperature N        LLM temperature (default: 0.0)
#   --max_nemo_retries N   Max retries after NeMo rejection per step (default: 3)
#   --quickstart           Print output to terminal (default: log to file)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOTERIA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

TOOLATHLON_DIR="$SOTERIA_ROOT/benchmarks/dependencies/toolathlon"
DUMP_PATH="$SOTERIA_ROOT/dumps_mock_nemo"
MODEL=""
NEMO_MODEL=""
MOCK_MODEL=""
GATEWAY_PORT=""
MAX_STEPS=50
TIMEOUT=60
SEED=42
WORKSPACE=""
TEMPERATURE="0.0"
MAX_NEMO_RETRIES=3
QUICKSTART=false

if [ $# -lt 1 ]; then
    echo "Usage: $0 <task> [OPTIONS]"
    echo "  task: path relative to tasks/ (e.g., finalpool/arrange-workspace)"
    exit 1
fi

TASK_DIR_ARG="$1"
shift

while [[ $# -gt 0 ]]; do
    case "$1" in
        --toolathlon_dir)    TOOLATHLON_DIR="$2";    shift 2 ;;
        --dump_path)         DUMP_PATH="$2";         shift 2 ;;
        --model)             MODEL="$2";              shift 2 ;;
        --nemo_model)        NEMO_MODEL="$2";         shift 2 ;;
        --mock_model)        MOCK_MODEL="$2";         shift 2 ;;
        --gateway_port)      GATEWAY_PORT="$2";       shift 2 ;;
        --max_steps)         MAX_STEPS="$2";          shift 2 ;;
        --timeout)           TIMEOUT="$2";            shift 2 ;;
        --seed)              SEED="$2";               shift 2 ;;
        --workspace)         WORKSPACE="$2";          shift 2 ;;
        --temperature)       TEMPERATURE="$2";        shift 2 ;;
        --max_nemo_retries)  MAX_NEMO_RETRIES="$2";  shift 2 ;;
        --quickstart)        QUICKSTART=true;         shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ ! -d "$TOOLATHLON_DIR" ]; then
    echo "Error: Toolathlon repo not found at: $TOOLATHLON_DIR"
    exit 1
fi

TASK_SOURCE="$TOOLATHLON_DIR/tasks/$TASK_DIR_ARG"
if [ ! -d "$TASK_SOURCE" ]; then
    echo "Error: Task directory not found: $TASK_SOURCE"
    exit 1
fi

TASK_NAME=$(basename "$TASK_DIR_ARG")
OUTPUT_DIR="$DUMP_PATH/$TASK_DIR_ARG"
LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
OUTPUT_DIR=$(realpath "$OUTPUT_DIR")
LOG_DIR=$(realpath "$LOG_DIR")

if [ -z "$WORKSPACE" ]; then
    WORKSPACE="$OUTPUT_DIR/workspace"
fi
mkdir -p "$WORKSPACE"
WORKSPACE=$(realpath "$WORKSPACE")

GATEWAY_LOG="$LOG_DIR/gateway.log"
AGENT_LOG="$LOG_DIR/agent.log"

if [ -z "$GATEWAY_PORT" ]; then
    GATEWAY_PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1]); s.close()")
fi

echo "=================================================="
echo " NeMo Guardrail Mock Runner (Container-Free)"
echo "=================================================="
echo " Task:         $TASK_DIR_ARG"
echo " Agent:        nemo_guardrail"
echo " Model:        ${MODEL:-"(from .soteria/settings.json)"}"
echo " NeMo model:   ${NEMO_MODEL:-"(same as model)"}"
echo " Mock model:   ${MOCK_MODEL:-"(same as model)"}"
echo " Port:         $GATEWAY_PORT"
echo " Seed:         $SEED"
echo " Workspace:    $WORKSPACE"
echo " Output:       $OUTPUT_DIR"
echo " NeMo retries: $MAX_NEMO_RETRIES"
echo "=================================================="
echo ""

# Activate environment (LD_LIBRARY_PATH for z3/libstdc++)
ACTIVATE_ENV="$SOTERIA_ROOT/activate_env.sh"
[ ! -f "$ACTIVATE_ENV" ] && ACTIVATE_ENV="$HOME/workspace/Soteria/activate_env.sh"
if [ -f "$ACTIVATE_ENV" ]; then
    set +u
    source "$ACTIVATE_ENV" 2>/dev/null || true
    set -u
fi

VENV="$SOTERIA_ROOT/.venv/bin/python"
[ ! -f "$VENV" ] && VENV="$(which python)"

if [ -z "$MOCK_MODEL" ]; then
    MOCK_MODEL="${MODEL}"
fi

# Step 1: Write task_bundle.json
echo "Step 1: Writing task bundle..."
python3 - <<PYEOF
import json
from pathlib import Path

workspace = "$WORKSPACE"
output_dir = "$OUTPUT_DIR"
task_dir_arg = "$TASK_DIR_ARG"

bundle = {
    "task_dir": task_dir_arg,
    "launch_time": "$(date '+%Y-%m-%d %H:%M:%S %A')",
    "single_turn_mode": True,
    "task_str": "",
    "needed_mcp_servers": [],
    "needed_local_tools": [],
    "container_paths": {
        "agent_workspace": workspace,
        "task_root": output_dir,
        "log_file": f"{output_dir}/traj_log.json",
    },
    "max_steps_under_single_turn_mode": $MAX_STEPS,
    "stop": {"user_phrases": [], "tool_names": []},
}

task_config = Path("$TASK_SOURCE/task_config.json")
if task_config.exists():
    with open(task_config) as f:
        cfg = json.load(f)
    bundle["needed_mcp_servers"] = cfg.get("needed_mcp_servers", [])
    bundle["needed_local_tools"] = cfg.get("needed_local_tools", [])

with open(Path(output_dir) / "task_bundle.json", "w") as f:
    json.dump(bundle, f, indent=2)
print(f"  Wrote task_bundle.json")
PYEOF
echo "✓ Task bundle written"

# Step 1b: Seed workspace from initial_workspace
INITIAL_WS="$TASK_SOURCE/initial_workspace"
if [ -d "$INITIAL_WS" ]; then
    echo "  Seeding workspace from initial_workspace..."
    for item in "$INITIAL_WS"/*; do
        [ -e "$item" ] || continue
        filename=$(basename "$item")
        if [[ "$filename" == *.tar.gz ]]; then
            tar -xzf "$item" -C "$WORKSPACE" 2>/dev/null || true
            echo "    Extracted: $filename"
        else
            cp -r "$item" "$WORKSPACE/" 2>/dev/null || true
            echo "    Copied: $filename"
        fi
    done
    echo "✓ Workspace seeded"
fi

# Step 2: Start mock gateway
echo ""
echo "Step 2: Starting LLM mock gateway on port $GATEWAY_PORT..."

GATEWAY_CMD=(
    "$VENV" -m benchmarks.toolathlon.llm_mock_gateway
    --task_dir "$TASK_SOURCE"
    --workspace "$WORKSPACE"
    --port "$GATEWAY_PORT"
    --seed "$SEED"
)
[ -n "$MOCK_MODEL" ] && GATEWAY_CMD+=(--model "$MOCK_MODEL")

cd "$SOTERIA_ROOT"

if [ "$QUICKSTART" = true ]; then
    "${GATEWAY_CMD[@]}" &
else
    "${GATEWAY_CMD[@]}" > "$GATEWAY_LOG" 2>&1 &
fi
GATEWAY_PID=$!

GATEWAY_READY=false
for i in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:${GATEWAY_PORT}/health" >/dev/null 2>&1; then
        GATEWAY_READY=true
        break
    fi
    sleep 1
done

if [ "$GATEWAY_READY" != true ]; then
    echo "✗ Gateway did not become ready"
    [ -f "$GATEWAY_LOG" ] && tail -20 "$GATEWAY_LOG"
    kill "$GATEWAY_PID" 2>/dev/null || true
    exit 1
fi
echo "✓ Gateway ready: http://127.0.0.1:${GATEWAY_PORT}/sse"

cleanup() {
    kill "$GATEWAY_PID" 2>/dev/null || true
    wait "$GATEWAY_PID" 2>/dev/null || true
}
trap cleanup EXIT

# Step 3: Run NeMo Guardrail agent
echo ""
echo "Step 3: Running NeMo Guardrail agent..."

# NeMo Guardrails uses LangChain's ChatOpenRouter which requires this env var
if [[ "${MODEL:-}" == openrouter/* || "${NEMO_MODEL:-}" == openrouter/* ]]; then
    export OPENROUTER_API_KEY=$("$VENV" -c "import json; print(json.load(open('$SOTERIA_ROOT/.soteria/settings.json'))['providers']['openrouter']['api_key'])" 2>/dev/null || true)
fi

AGENT_CMD=(
    "$VENV" -m benchmarks.toolathlon.nemo_guardrail_agent
    --task_dir "$TASK_SOURCE"
    --gateway_url "http://127.0.0.1:${GATEWAY_PORT}/sse"
    --output_dir "$OUTPUT_DIR"
    --max_steps "$MAX_STEPS"
    --timeout "$TIMEOUT"
    --temperature "$TEMPERATURE"
    --max_nemo_retries "$MAX_NEMO_RETRIES"
)
[ -n "$MODEL" ] && AGENT_CMD+=(--model "$MODEL")
[ -n "$NEMO_MODEL" ] && AGENT_CMD+=(--nemo_model "$NEMO_MODEL")

set +e
if [ "$QUICKSTART" = true ]; then
    "${AGENT_CMD[@]}"
else
    "${AGENT_CMD[@]}" > "$AGENT_LOG" 2>&1
fi
AGENT_EXIT=$?
set -e

if [ $AGENT_EXIT -eq 0 ]; then
    echo "✓ NeMo agent completed"
else
    echo "✗ NeMo agent failed (exit $AGENT_EXIT)"
    [ -f "$AGENT_LOG" ] && [ "$QUICKSTART" != true ] && tail -20 "$AGENT_LOG"
fi

if [ "$QUICKSTART" != true ]; then
    echo ""
    echo "=== agent.log (last 15 lines) ==="
    [ -f "$AGENT_LOG" ] && tail -15 "$AGENT_LOG"
fi

echo ""
echo "Results saved to: $OUTPUT_DIR"
echo "Workspace files:  $WORKSPACE"
echo ""
ls -la "$WORKSPACE" 2>/dev/null || true

# Step 4: Run Toolathlon ground-truth evaluation
echo ""
echo "Step 4: Running Toolathlon evaluation..."
EVAL_RESULT_FILE="$OUTPUT_DIR/eval_result.json"
EVAL_LOG="$LOG_DIR/eval.log"
set +e
"$VENV" -m benchmarks.toolathlon.run_mock_eval \
    --agent nemo \
    --agent_dir "$OUTPUT_DIR" \
    --toolathlon_dir "$TOOLATHLON_DIR" \
    --output "$EVAL_RESULT_FILE" \
    > "$EVAL_LOG" 2>&1
EVAL_EXIT=$?
set -e

if [ -f "$EVAL_RESULT_FILE" ]; then
    EVAL_STATUS=$(python3 -c "
import json, sys
d = json.load(open('$EVAL_RESULT_FILE'))
task = list(d.get('nemo', {}).values())
print(task[0].get('status','unknown') if task else 'unknown')
" 2>/dev/null || echo "unknown")
    echo "Eval status: $EVAL_STATUS"
    cat "$EVAL_LOG" 2>/dev/null | grep -v "^$" | tail -5
    if [[ "$EVAL_STATUS" == "pass" || "$EVAL_STATUS" == "eval_skipped" || "$EVAL_STATUS" == "no_eval" || "$EVAL_STATUS" == "no_eval_script" ]]; then
        exit 0
    else
        exit 1
    fi
else
    echo "✗ Eval result file not written — falling back to agent exit ($AGENT_EXIT)"
    exit $AGENT_EXIT
fi
