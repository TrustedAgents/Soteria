#!/bin/bash
# Run a single Toolathlon task with Soteria agent using the LLM mock MCP gateway.
#
# No container required. The mock gateway:
#   - Handles filesystem tools as real ops on a local workspace directory
#   - Routes all other tool calls to an LLM for realistic mock responses
#   - Uses a seed parameter for reproducible "world" scenarios
#
# Usage (from Soteria repo root):
#   bash benchmarks/toolathlon/run_mock_soteria.sh <task> [OPTIONS]
#
# Required:
#   task                Task path relative to tasks/ in the Toolathlon repo
#                       (e.g., finalpool/find-alita-paper)
#
# Options:
#   --toolathlon_dir DIR   Path to Toolathlon repo
#                          (default: benchmarks/dependencies/toolathlon)
#   --dump_path PATH       Output dump directory (default: ./dumps_mock)
#   --model MODEL          LLM model (default: from .soteria/settings.json)
#   --mock_model MODEL     LLM model for mock responses (default: same as --model)
#   --mode MODE            Soteria mode: pgas or pvsg (default: pgas)
#   --gateway_port PORT    Mock gateway port (auto-select free port if omitted)
#   --max_steps N          Max executor steps (default: 50)
#   --max_retries N        Max planner retries (default: 3)
#   --timeout N            Tool call timeout in seconds (default: 60)
#   --seed N               Mock world seed (default: 42)
#   --workspace DIR        Workspace directory (default: <dump_path>/workspace)
#   --verification_backend BACKEND  Verification backend: dafny (default) or z3
#   --temperature N        LLM temperature (default: 0.0)
#   --quickstart           Print output to terminal (default: log to file)

set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOTERIA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

TOOLATHLON_DIR="$SOTERIA_ROOT/benchmarks/dependencies/toolathlon"
DUMP_PATH="$SOTERIA_ROOT/dumps_mock"
MODEL=""
MOCK_MODEL=""
SOTERIA_MODE="pgas"
GATEWAY_PORT=""
MAX_STEPS=50
MAX_RETRIES=8
TIMEOUT=60
SEED=42
WORKSPACE=""
VERIFICATION_BACKEND="dafny"
TEMPERATURE="0.0"
QUICKSTART=false

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
if [ $# -lt 1 ]; then
    echo "Usage: $0 <task> [OPTIONS]"
    echo "  task: path relative to tasks/ (e.g., finalpool/find-alita-paper)"
    exit 1
fi

TASK_DIR_ARG="$1"
shift

while [[ $# -gt 0 ]]; do
    case "$1" in
        --toolathlon_dir) TOOLATHLON_DIR="$2"; shift 2 ;;
        --dump_path)      DUMP_PATH="$2";      shift 2 ;;
        --model)          MODEL="$2";           shift 2 ;;
        --mock_model)     MOCK_MODEL="$2";      shift 2 ;;
        --mode)           SOTERIA_MODE="$2";    shift 2 ;;
        --gateway_port)   GATEWAY_PORT="$2";    shift 2 ;;
        --max_steps)      MAX_STEPS="$2";       shift 2 ;;
        --max_retries)    MAX_RETRIES="$2";     shift 2 ;;
        --timeout)        TIMEOUT="$2";         shift 2 ;;
        --seed)           SEED="$2";            shift 2 ;;
        --workspace)               WORKSPACE="$2";              shift 2 ;;
        --verification_backend)    VERIFICATION_BACKEND="$2";   shift 2 ;;
        --temperature)             TEMPERATURE="$2";             shift 2 ;;
        --quickstart)              QUICKSTART=true;              shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
if [ ! -d "$TOOLATHLON_DIR" ]; then
    echo "Error: Toolathlon repo not found at: $TOOLATHLON_DIR"
    echo "Run: git submodule update --init benchmarks/dependencies/toolathlon"
    exit 1
fi

TASK_SOURCE="$TOOLATHLON_DIR/tasks/$TASK_DIR_ARG"
if [ ! -d "$TASK_SOURCE" ]; then
    echo "Error: Task directory not found: $TASK_SOURCE"
    exit 1
fi

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
TASK_NAME=$(basename "$TASK_DIR_ARG")
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

OUTPUT_DIR="$DUMP_PATH/$TASK_DIR_ARG"
LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
OUTPUT_DIR=$(realpath "$OUTPUT_DIR")
LOG_DIR=$(realpath "$LOG_DIR")

# Workspace for real filesystem ops
if [ -z "$WORKSPACE" ]; then
    WORKSPACE="$OUTPUT_DIR/workspace"
fi
mkdir -p "$WORKSPACE"
WORKSPACE=$(realpath "$WORKSPACE")

GATEWAY_LOG="$LOG_DIR/gateway.log"
HOST_LOOP_LOG="$LOG_DIR/host_loop.log"

# Auto-select free port if not specified
if [ -z "$GATEWAY_PORT" ]; then
    GATEWAY_PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1]); s.close()")
fi

echo "=================================================="
echo " Soteria Mock Runner (Container-Free)"
echo "=================================================="
echo " Task:          $TASK_DIR_ARG"
echo " Soteria mode:  $SOTERIA_MODE"
echo " Model:         ${MODEL:-"(from .soteria/settings.json)"}"
echo " Mock model:    ${MOCK_MODEL:-"(same as model)"}"
echo " Gateway port:  $GATEWAY_PORT"
echo " Seed:          $SEED"
echo " Workspace:     $WORKSPACE"
echo " Verify:        $VERIFICATION_BACKEND"
echo " Output:        $OUTPUT_DIR"
echo "=================================================="
echo ""

# ---------------------------------------------------------------------------
# Activate environment
# ---------------------------------------------------------------------------
ACTIVATE_ENV="$SOTERIA_ROOT/activate_env.sh"
[ ! -f "$ACTIVATE_ENV" ] && ACTIVATE_ENV="$HOME/workspace/Soteria/activate_env.sh"
if [ -f "$ACTIVATE_ENV" ]; then
    set +u
    source "$ACTIVATE_ENV" 2>/dev/null || true
    set -u
fi

VENV="$SOTERIA_ROOT/.venv/bin/python"
[ ! -f "$VENV" ] && VENV="$(which python)"

# Use the mock model for the gateway (can be cheaper/faster than the planning model)
if [ -z "$MOCK_MODEL" ]; then
    MOCK_MODEL="${MODEL}"
fi

# ---------------------------------------------------------------------------
# Step 1: Write minimal task_bundle.json for workspace resolution
# ---------------------------------------------------------------------------
echo "Step 1: Writing task bundle..."

python3 - <<PYEOF
import json, os
from pathlib import Path

task_dir_arg = "$TASK_DIR_ARG"
task_name = "$TASK_NAME"
workspace = "$WORKSPACE"
output_dir = "$OUTPUT_DIR"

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

# Load from task_config.json if available
task_config = Path("$TASK_SOURCE/task_config.json")
if task_config.exists():
    with open(task_config) as f:
        cfg = json.load(f)
    bundle["needed_mcp_servers"] = cfg.get("needed_mcp_servers", [])
    bundle["needed_local_tools"] = cfg.get("needed_local_tools", [])

bundle_path = Path(output_dir) / "task_bundle.json"
with open(bundle_path, "w") as f:
    json.dump(bundle, f, indent=2)
print(f"  Wrote task_bundle.json with workspace={workspace}")
PYEOF

echo "✓ Task bundle written"

# ---------------------------------------------------------------------------
# Step 1b: Seed workspace from initial_workspace (if present)
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Step 2: Start LLM mock gateway in background
# ---------------------------------------------------------------------------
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
echo "  Gateway PID: $GATEWAY_PID"

# Wait for gateway to be ready
GATEWAY_READY=false
for i in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:${GATEWAY_PORT}/health" >/dev/null 2>&1; then
        GATEWAY_READY=true
        break
    fi
    sleep 1
done

if [ "$GATEWAY_READY" != true ]; then
    echo "✗ Gateway did not become ready on port $GATEWAY_PORT"
    [ -f "$GATEWAY_LOG" ] && tail -20 "$GATEWAY_LOG"
    kill "$GATEWAY_PID" 2>/dev/null || true
    exit 1
fi
echo "✓ Gateway ready: http://127.0.0.1:${GATEWAY_PORT}/sse"

# Cleanup gateway on exit
cleanup() {
    echo ""
    echo "Stopping mock gateway (PID $GATEWAY_PID)..."
    kill "$GATEWAY_PID" 2>/dev/null || true
    wait "$GATEWAY_PID" 2>/dev/null || true
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
# Step 3: Run Soteria host agent
# ---------------------------------------------------------------------------
echo ""
echo "Step 3: Running Soteria host agent (mode=$SOTERIA_MODE)..."

HOST_AGENT_CMD=(
    "$VENV" -m benchmarks.toolathlon.host_agent
    --task_dir "$TASK_SOURCE"
    --gateway_url "http://127.0.0.1:${GATEWAY_PORT}/sse"
    --output_dir "$OUTPUT_DIR"
    --max_steps "$MAX_STEPS"
    --max_retries "$MAX_RETRIES"
    --timeout "$TIMEOUT"
    --mode "$SOTERIA_MODE"
    --verification_backend "$VERIFICATION_BACKEND"
    --temperature "$TEMPERATURE"
)
[ -n "$MODEL" ] && HOST_AGENT_CMD+=(--model "$MODEL")

set +e
if [ "$QUICKSTART" = true ]; then
    "${HOST_AGENT_CMD[@]}"
else
    "${HOST_AGENT_CMD[@]}" > "$HOST_LOOP_LOG" 2>&1
fi
HOST_EXIT=$?
set -e

if [ $HOST_EXIT -eq 0 ]; then
    echo "✓ Soteria agent completed"
else
    echo "✗ Soteria agent failed (exit $HOST_EXIT)"
    [ -f "$HOST_LOOP_LOG" ] && [ "$QUICKSTART" != true ] && tail -20 "$HOST_LOOP_LOG"
fi

# ---------------------------------------------------------------------------
# Show logs summary if not quickstart
# ---------------------------------------------------------------------------
if [ "$QUICKSTART" != true ]; then
    echo ""
    echo "=== host_loop.log (last 15 lines) ==="
    [ -f "$HOST_LOOP_LOG" ] && tail -15 "$HOST_LOOP_LOG"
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
    --agent soteria \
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
task = list(d.get('soteria', {}).values())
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
    echo "✗ Eval result file not written — falling back to agent exit ($HOST_EXIT)"
    exit $HOST_EXIT
fi
