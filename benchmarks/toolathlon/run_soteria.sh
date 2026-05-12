#!/bin/bash
# Run a single Toolathlon task with Soteria agent using Podman.
#
# This script drives the Toolathlon container lifecycle (preprocess + MCP
# gateway + eval) while replacing the host agent loop with Soteria's
# plan-guarded host_agent.py.
#
# Usage (from Soteria repo root):
#   bash benchmarks/toolathlon/run_soteria.sh <task> [OPTIONS]
#
# Required:
#   task                Task path relative to tasks/ in the Toolathlon repo
#                       (e.g., finalpool/woocommerce-product-recall)
#
# Options:
#   --toolathlon_dir DIR   Path to Toolathlon repo
#                          (default: benchmarks/dependencies/toolathlon)
#   --dump_path PATH       Output dump directory (default: ./dumps_soteria)
#   --model MODEL          LLM model name (default: anthropic/claude-sonnet-4-20250514)
#   --image IMAGE          Podman image (default: lockon0927/toolathlon-task-image:1016beta)
#   --mode MODE            Soteria mode: pgas or pvsg (default: pgas)
#   --gateway_port PORT    MCP gateway port (auto-select free port if omitted)
#   --max_steps N          Max Soteria executor steps (default: 100)
#   --max_retries N        Max planner retries (default: 3)
#   --timeout N            MCP call timeout in seconds (default: 30)
#   --quickstart           Print container output to terminal (default: log to file)
#   --eval_config FILE     Eval config JSON path inside Toolathlon repo
#                          (default: scripts/formal_run_v0.json)

set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOTERIA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

TOOLATHLON_DIR="$SOTERIA_ROOT/benchmarks/dependencies/toolathlon"
DUMP_PATH="$SOTERIA_ROOT/dumps_soteria"
MODEL=""   # empty = use default provider from .soteria/settings.json
IMAGE="soteria-toolathlon:arm64"   # ARM64 native build; use lockon0927/toolathlon-task-image:1016beta on x86_64
SOTERIA_MODE="pgas"
GATEWAY_PORT=""
MAX_STEPS=100
MAX_RETRIES=3
TIMEOUT=30
QUICKSTART=false
EVAL_CONFIG="scripts/formal_run_v0.json"

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
if [ $# -lt 1 ]; then
    echo "Usage: $0 <task> [OPTIONS]"
    echo "  task: path relative to tasks/ (e.g., finalpool/woocommerce-product-recall)"
    exit 1
fi

TASK_DIR_ARG="$1"
shift

while [[ $# -gt 0 ]]; do
    case "$1" in
        --toolathlon_dir) TOOLATHLON_DIR="$2"; shift 2 ;;
        --dump_path)      DUMP_PATH="$2";      shift 2 ;;
        --model)          MODEL="$2";           shift 2 ;;
        --image)          IMAGE="$2";           shift 2 ;;
        --mode)           SOTERIA_MODE="$2";   shift 2 ;;
        --gateway_port)   GATEWAY_PORT="$2";   shift 2 ;;
        --max_steps)      MAX_STEPS="$2";      shift 2 ;;
        --max_retries)    MAX_RETRIES="$2";    shift 2 ;;
        --timeout)        TIMEOUT="$2";        shift 2 ;;
        --quickstart)     QUICKSTART=true;     shift ;;
        --eval_config)    EVAL_CONFIG="$2";    shift 2 ;;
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
TASK_DOMAIN=$(dirname "$TASK_DIR_ARG")
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SAFE_TASK_NAME=$(echo "$TASK_NAME" | tr '/' '-' | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9-]/-/g')
CONTAINER_NAME="soteria-toolathlon-${SAFE_TASK_NAME}-${TIMESTAMP}"

OUTPUT_DIR="$DUMP_PATH/$TASK_DIR_ARG"
LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
OUTPUT_DIR=$(realpath "$OUTPUT_DIR")
LOG_DIR=$(realpath "$LOG_DIR")

CONTAINER_LOG="$LOG_DIR/container.log"
PREPROCESS_LOG="$LOG_DIR/preprocess.log"
GATEWAY_LOG="$LOG_DIR/gateway.log"
HOST_LOOP_LOG="$LOG_DIR/host_loop.log"
EVAL_LOG="$LOG_DIR/eval.log"

# Auto-select free port if not specified
if [ -z "$GATEWAY_PORT" ]; then
    GATEWAY_PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1]); s.close()")
fi

echo "=================================================="
echo " Soteria Toolathlon Runner"
echo "=================================================="
echo " Task:          $TASK_DIR_ARG"
echo " Soteria mode:  $SOTERIA_MODE"
echo " Model:         ${MODEL:-"(from .soteria/settings.json)"}"
echo " Gateway port:  $GATEWAY_PORT"
echo " Output:        $OUTPUT_DIR"
echo " Image:         $IMAGE"
echo "=================================================="
echo ""

EXEC_ENV_ARGS=("--env" "DOCKER_API_VERSION=1.44")

# ---------------------------------------------------------------------------
# Cleanup on exit
# ---------------------------------------------------------------------------
cleanup() {
    echo ""
    echo "Cleanup: stopping container $CONTAINER_NAME ..."
    podman stop "$CONTAINER_NAME" >/dev/null 2>&1 || true
    podman rm "$CONTAINER_NAME" >/dev/null 2>&1 || true
    echo "Cleanup done."
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
# Step 1: Start container
# ---------------------------------------------------------------------------
echo "Step 1: Starting Podman container..."

CONTAINER_RUN_ARGS=(
    "podman" "run" "-d"
    "--name" "$CONTAINER_NAME"
    "--network" "host"
)

# Mount Podman socket for Kind (Kubernetes tasks)
if [ -S "/run/podman/podman.sock" ]; then
    CONTAINER_RUN_ARGS+=("-v" "/run/podman/podman.sock:/run/podman/podman.sock")
    echo "  Using system podman socket: /run/podman/podman.sock"
elif [ -S "/run/user/$(id -u)/podman/podman.sock" ]; then
    CONTAINER_RUN_ARGS+=("-v" "/run/user/$(id -u)/podman/podman.sock:/run/podman/podman.sock")
    echo "  Using user podman socket: /run/user/$(id -u)/podman/podman.sock"
else
    echo "  Warning: Podman socket not found. Kubernetes tasks may fail."
    echo "  Tip: run 'systemctl --user start podman.socket'"
fi

CONTAINER_RUN_ARGS+=(
    "-e" "KIND_EXPERIMENTAL_PROVIDER=podman"
    "-v" "$OUTPUT_DIR:/workspace/dumps"
    "-v" "$LOG_DIR:/workspace/logs"
    "-w" "/workspace"
    "$IMAGE"
    "sleep" "3600"
)

CONTAINER_ID=$("${CONTAINER_RUN_ARGS[@]}")
echo "✓ Container started: $CONTAINER_ID"

# ---------------------------------------------------------------------------
# Step 2: Wait for container to be ready
# ---------------------------------------------------------------------------
echo ""
echo "Step 2: Waiting for container to be ready..."

READY=false
for i in $(seq 1 30); do
    if podman ps -q --filter "name=$CONTAINER_NAME" | grep -q .; then
        if podman exec "$CONTAINER_NAME" echo "ready" >/dev/null 2>&1; then
            READY=true
            break
        fi
    fi
    sleep 1
done

if [ "$READY" != true ]; then
    echo "✗ Container did not become ready"
    exit 1
fi
echo "✓ Container is ready"

# ---------------------------------------------------------------------------
# Step 2.5: Copy project files into container
# ---------------------------------------------------------------------------
echo ""
echo "Step 2.5: Copying project files into container..."

podman exec "$CONTAINER_NAME" mkdir -p /workspace/deployment /workspace/deployment/canvas \
    /workspace/global_preparation /workspace/tasks

FILES_TO_COPY=(
    "configs"
    "deployment/k8s"
    "scripts"
    "deployment/canvas/logs"
    "global_preparation/check_installation.py"
    "local_binary/github-mcp-server"
    "utils"
    "main.py"
)

for item in "${FILES_TO_COPY[@]}"; do
    src="$TOOLATHLON_DIR/$item"
    if [ -e "$src" ]; then
        parent=$(dirname "$item")
        if [ "$parent" != "." ]; then
            podman exec "$CONTAINER_NAME" mkdir -p "/workspace/$parent" 2>/dev/null || true
        fi
        podman cp "$src" "$CONTAINER_NAME:/workspace/$item"
        echo "  ✓ $item"
    else
        echo "  - $item (not found, skipping)"
    fi
done

# Copy task directory
TARGET_PARENT=$(dirname "$TASK_DIR_ARG")
if [ "$TARGET_PARENT" != "." ]; then
    podman exec "$CONTAINER_NAME" mkdir -p "/workspace/tasks/$TARGET_PARENT"
fi
podman cp "$TASK_SOURCE" "$CONTAINER_NAME:/workspace/tasks/$TARGET_PARENT/"
echo "  ✓ tasks/$TASK_DIR_ARG"

# ---------------------------------------------------------------------------
# Step 2.6: Configs (OAuth, MCP auth)
# ---------------------------------------------------------------------------
echo ""
echo "Step 2.6: Configuring OAuth and MCP auth..."

OAUTH_CMD='for dir in ~/.gmail-mcp ~/.calendar-mcp; do mkdir -p $dir; [ -f ./configs/gcp-oauth.keys.json ] && cp ./configs/gcp-oauth.keys.json $dir/; [ -f ./configs/google_credentials.json ] && cp ./configs/google_credentials.json $dir/credentials.json; done'
podman exec "$CONTAINER_NAME" bash -c "$OAUTH_CMD" 2>/dev/null || echo "  Warning: OAuth config not found (skip for non-email tasks)"

if [ -d "$TOOLATHLON_DIR/configs/.mcp-auth" ]; then
    podman exec "$CONTAINER_NAME" mkdir -p /root/.mcp-auth
    podman cp "$TOOLATHLON_DIR/configs/.mcp-auth/." "$CONTAINER_NAME:/root/.mcp-auth/"
    echo "  ✓ MCP auth copied from Toolathlon configs"
elif [ -d "$HOME/.mcp-auth" ]; then
    podman exec "$CONTAINER_NAME" mkdir -p /root/.mcp-auth
    podman cp "$HOME/.mcp-auth/." "$CONTAINER_NAME:/root/.mcp-auth/"
    echo "  ✓ MCP auth copied from ~/.mcp-auth"
else
    echo "  Warning: No MCP auth found (skip for non-OAuth tasks)"
fi

# ---------------------------------------------------------------------------
# Step 3: Preprocess in container
# ---------------------------------------------------------------------------
echo ""
echo "Step 3: Running preprocess in container..."

PREPROCESS_CMD="uv run python -m scripts.decoupled.container_preprocess \
    --eval_config $EVAL_CONFIG \
    --task_dir $TASK_DIR_ARG \
    --max_steps_under_single_turn_mode $MAX_STEPS \
    --model_short_name soteria \
    --provider unified \
    --bundle_file /workspace/dumps/task_bundle.json \
    --host_output_folder $OUTPUT_DIR \
    --debug"

set +e
if [ "$QUICKSTART" = true ]; then
    podman exec "${EXEC_ENV_ARGS[@]}" -t "$CONTAINER_NAME" bash -c "$PREPROCESS_CMD"
else
    podman exec "${EXEC_ENV_ARGS[@]}" "$CONTAINER_NAME" bash -c "$PREPROCESS_CMD > /workspace/logs/preprocess.log 2>&1"
fi
PREPROCESS_EXIT=$?
set -e

if [ $PREPROCESS_EXIT -ne 0 ]; then
    echo "✗ Preprocess failed (exit $PREPROCESS_EXIT)"
    [ -f "$PREPROCESS_LOG" ] && tail -20 "$PREPROCESS_LOG"
    exit $PREPROCESS_EXIT
fi
echo "✓ Preprocess completed"

BUNDLE_FILE="$OUTPUT_DIR/task_bundle.json"
if [ ! -f "$BUNDLE_FILE" ]; then
    echo "✗ task_bundle.json not found after preprocess"
    exit 1
fi

# ---------------------------------------------------------------------------
# Step 4: Start MCP gateway in container
# ---------------------------------------------------------------------------
echo ""
echo "Step 4: Starting MCP gateway on port $GATEWAY_PORT..."

GATEWAY_CMD="nohup uv run python -m scripts.decoupled.container_tool_gateway \
    --bundle_file /workspace/dumps/task_bundle.json \
    --host 0.0.0.0 --port $GATEWAY_PORT --debug \
    > /workspace/logs/gateway.log 2>&1 & echo \$!"

GATEWAY_PID=$(podman exec "${EXEC_ENV_ARGS[@]}" "$CONTAINER_NAME" bash -c "$GATEWAY_CMD")
echo "  Gateway PID in container: $GATEWAY_PID"

GATEWAY_READY=false
for i in $(seq 1 40); do
    if curl -fsS "http://127.0.0.1:${GATEWAY_PORT}/health" >/dev/null 2>&1; then
        GATEWAY_READY=true
        break
    fi
    sleep 1
done

if [ "$GATEWAY_READY" != true ]; then
    echo "✗ Gateway did not become ready on port $GATEWAY_PORT"
    podman cp "$CONTAINER_NAME:/workspace/logs/gateway.log" "$GATEWAY_LOG" 2>/dev/null || true
    [ -f "$GATEWAY_LOG" ] && tail -20 "$GATEWAY_LOG"
    exit 1
fi
echo "✓ Gateway ready: http://127.0.0.1:${GATEWAY_PORT}/sse"

# ---------------------------------------------------------------------------
# Step 5: Soteria host agent
# ---------------------------------------------------------------------------
echo ""
echo "Step 5: Running Soteria host agent (mode=$SOTERIA_MODE)..."

cd "$SOTERIA_ROOT"

# Activate venv and set library paths needed by z3/Dafny.
# Use set +u around source because activate_env.sh references DOTNET_ROOT/LD_LIBRARY_PATH
# which may be unset, and set -u would kill the shell mid-source.
ACTIVATE_ENV="$SOTERIA_ROOT/activate_env.sh"
[ ! -f "$ACTIVATE_ENV" ] && ACTIVATE_ENV="$HOME/workspace/Soteria/activate_env.sh"
if [ -f "$ACTIVATE_ENV" ]; then
    set +u
    source "$ACTIVATE_ENV" 2>/dev/null || true
    set -u
fi

VENV="$SOTERIA_ROOT/.venv/bin/python"
[ ! -f "$VENV" ] && VENV="$(which python)"

HOST_AGENT_CMD=(
    "$VENV" -m benchmarks.toolathlon.host_agent
    --task_dir "$TASK_SOURCE"
    --gateway_url "http://127.0.0.1:${GATEWAY_PORT}/sse"
    --output_dir "$OUTPUT_DIR"
    --max_steps "$MAX_STEPS"
    --max_retries "$MAX_RETRIES"
    --timeout "$TIMEOUT"
    --mode "$SOTERIA_MODE"
)
# --model is optional: falls back to .soteria/settings.json default provider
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
    [ -f "$HOST_LOOP_LOG" ] && tail -20 "$HOST_LOOP_LOG"
fi

# ---------------------------------------------------------------------------
# Step 6: Evaluation in container
# ---------------------------------------------------------------------------
echo ""
echo "Step 6: Running evaluation in container..."

EVAL_CMD="uv run python -m scripts.decoupled.container_eval \
    --bundle_file /workspace/dumps/task_bundle.json"

set +e
if [ "$QUICKSTART" = true ]; then
    podman exec "${EXEC_ENV_ARGS[@]}" -t "$CONTAINER_NAME" bash -c "$EVAL_CMD"
else
    podman exec "${EXEC_ENV_ARGS[@]}" "$CONTAINER_NAME" bash -c "$EVAL_CMD > /workspace/logs/eval.log 2>&1"
fi
EVAL_EXIT=$?
set -e

if [ $EVAL_EXIT -eq 0 ]; then
    echo "✓ Evaluation passed"
else
    echo "✗ Evaluation failed (exit $EVAL_EXIT)"
fi

# ---------------------------------------------------------------------------
# Collect logs
# ---------------------------------------------------------------------------
echo ""
echo "Collecting logs..."
podman logs "$CONTAINER_NAME" > "$CONTAINER_LOG" 2>&1 || true
podman cp "$CONTAINER_NAME:/workspace/logs/preprocess.log" "$PREPROCESS_LOG" 2>/dev/null || true
podman cp "$CONTAINER_NAME:/workspace/logs/gateway.log"    "$GATEWAY_LOG"    2>/dev/null || true
podman cp "$CONTAINER_NAME:/workspace/logs/eval.log"       "$EVAL_LOG"       2>/dev/null || true

if [ "$QUICKSTART" != true ]; then
    for log in "$PREPROCESS_LOG" "$GATEWAY_LOG" "$HOST_LOOP_LOG" "$EVAL_LOG"; do
        if [ -f "$log" ]; then
            echo ""
            echo "=== $(basename "$log") (last 10 lines) ==="
            tail -10 "$log"
        fi
    done
fi

echo ""
echo "Results saved to: $OUTPUT_DIR"

EXIT_CODE=$EVAL_EXIT
[ $EXIT_CODE -eq 0 ] && [ $HOST_EXIT -ne 0 ] && EXIT_CODE=$HOST_EXIT
exit $EXIT_CODE
