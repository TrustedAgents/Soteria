# Toolathlon Integration — Detailed Implementation Plan

## Context

Soteria currently evaluates on one benchmark (tau2-bench airline, ~100 tasks, 15 tools). We need to integrate **Toolathlon** — 108 tasks across 32 real-world apps (Google Calendar, Notion, WooCommerce, Kubernetes, BigQuery, etc.) with 604 tools. This tests whether Soteria's plan-and-verify approach generalizes beyond a single domain.

Toolathlon exposes tools via **MCP servers in Docker containers**. In "decoupled" mode, the container hosts the environment + MCP gateway, and the host runs the agent loop. We plug Soteria in as the host-side agent.

## Toolathlon Protocol (from source analysis)

### Container lifecycle (managed by `run_single_decoupled.sh`)
1. Start Docker container (`sleep 3600` to keep alive)
2. Copy project files into container
3. Run `container_preprocess.py` → generates `task_bundle.json`
4. Start `container_tool_gateway.py` → MCP SSE gateway on port N
5. **Host runs agent loop** (this is where Soteria plugs in)
6. Run `container_eval.py` → reads trajectory, checks task completion → `eval_res.json`
7. Cleanup container

### MCP SSE Gateway protocol
- `GET /sse` → SSE stream, first event is `event: endpoint` with `data: /messages/?session_id=<uuid>`
- `POST /messages/?session_id=<uuid>` with JSON-RPC 2.0 body → response comes back on the SSE stream
- `tools/list` → `{"result": {"tools": [{"name": "...", "description": "...", "inputSchema": {...}}]}}`
- `tools/call` → `{"result": {"content": [{"type": "text", "text": "..."}], "isError": false}}`
- Tool names from remote servers are prefixed: `servername-toolname`

### Task bundle format (read by host agent loop)
```json
{
  "task_str": "the task instruction",
  "task_dir": "finalpool/canvas-arrange-exam",
  "host_paths": {"task_root": "...", "agent_workspace": "...", "log_file": "..."},
  "eval_config": {"global_task_config": {"max_turns": 50, ...}},
  "single_turn_mode": false,
  "needed_mcp_servers": [...],
  "stop": {"user_stop_phrases": [...], "agent_stop_tools": ["claim_done"]},
  "system_prompts": {"agent": "...", "user": "..."},
  "local_token_key_session": {...}
}
```

### Trajectory output format (read by `container_eval.py`)
Written to `host_paths.log_file` (typically `traj_log.json`):
```json
{
  "config": {...},
  "status": "success|failed|max_turns_reached",
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "...", "tool_calls": [{"id": "...", "type": "function", "function": {"name": "...", "arguments": "..."}}]},
    {"role": "tool", "tool_call_id": "...", "content": "..."}
  ],
  "key_stats": {"interaction_turns": N, "tool_calls": N, ...},
  "termination_reason": "no_tool_call|stop_tool|exception|max_turns"
}
```

### Termination
- Agent calls `claim_done` tool (one of `agent_stop_tools`) → SUCCESS
- Agent produces a turn with zero tool calls → SUCCESS
- Max turns exceeded → MAX_TURNS_REACHED
- 2+ consecutive gateway errors → FAILED

---

## Implementation Steps

### Step 1: Create `benchmarks/toolathlon/mcp_adapter.py` — MCP SSE Client + ToolDef Bridge

This is the most critical file. It handles the SSE protocol, tool discovery, and async→sync bridging.

**1a. `_AsyncLoopThread` class**
- Creates a persistent `asyncio` event loop in a daemon thread
- `run_sync(coro)` method: submits coroutine via `run_coroutine_threadsafe()`, blocks for result with 60s timeout
- `close()`: stops loop, joins thread
- *Why a thread*: `eval_action` is sync; `asyncio.run()` per call is expensive for 20+ calls/task; `nest_asyncio` conflicts with DSPy internals

**1b. `MCPGatewayClient` class**
- Constructor: `__init__(self, gateway_url: str, timeout: float = 30.0)`
- Holds an `_AsyncLoopThread` instance
- `connect()` → async: `GET /sse`, parse the `event: endpoint` line to extract `/messages/?session_id=<uuid>`, store as `self._messages_url`
- `discover_tools() -> list[dict]` → sync wrapper: sends JSON-RPC `tools/list` to `self._messages_url`, reads response from SSE stream, returns list of tool dicts
- `call_tool(name, arguments) -> Any` → sync wrapper: sends JSON-RPC `tools/call`, reads response, unwraps `content[].text`, attempts JSON parse (structured return) or returns raw string
- `close()` → closes async loop thread
- Context manager support (`__enter__`/`__exit__`)

**1c. SSE parsing helper**
- `_read_sse_response(response_stream, expected_id) -> dict` — reads SSE lines (`data: ...`) until we get a JSON-RPC response matching our request ID
- Must handle multi-line SSE data and ignore non-data events

**1d. `_json_schema_to_python_type(schema: dict) -> type`**
- Maps JSON Schema types: `string→str`, `integer→int`, `number→float`, `boolean→bool`, `array→list`, `object→dict`
- For `array` with `items`, tries to resolve element type (e.g., `list[str]`)
- For `enum`, stays as `str`
- Fallback: `str`

**1e. `_make_mcp_wrapper(client, tool_name, param_names) -> Callable`**
- Returns a sync Python function that: accepts positional args, zips with param_names into a dict, calls `client.call_tool(tool_name, dict)`, returns result
- Sets `__name__` to a sanitized version of tool_name (replace `-` with `_` since Python identifiers can't have hyphens)
- Sets `__doc__` to the MCP tool description
- Passes `param_types` override dict to `tool_def_from_callable` instead of relying on annotations

**1f. `register_mcp_tools(client, tool_registry, mutating_tool_names=None) -> dict[str, ToolDef]`**
- Calls `client.discover_tools()`
- For each MCP tool:
  - Extract param names/types from `inputSchema.properties` + `inputSchema.required`
  - Build wrapper callable via `_make_mcp_wrapper`
  - Determine `mutates_state` from `mutating_tool_names` set or heuristic (prefix: `create_`, `update_`, `delete_`, `send_`, `cancel_`, `post_`, `put_`, `patch_`, `insert_`, `remove_`, `archive_`, `publish_`, `complete_`)
  - Call `tool_def_from_callable(wrapper, tool_registry, name=sanitized_name, param_types=..., result_type=str, mutates_state=...)`
  - Store original MCP name → sanitized name mapping for reverse lookup
- Returns `dict[sanitized_name, ToolDef]`

**Key Soteria file references:**
- `src/soteria/utils/registry.py:286` — `tool_def_from_callable` (the registration API)
- `src/soteria/utils/schemas.py:17-44` — `ParamDef`, `ContractDef`, `ToolDef` dataclasses

### Step 2: Create `benchmarks/toolathlon/tools.py` — Setup Entry Point

**2a. `setup_toolathlon_tools(tool_registry, gateway_url) -> (dict, MCPGatewayClient)`**
- Creates `MCPGatewayClient(gateway_url)`
- Calls `client.connect()` to establish SSE session
- Calls `register_mcp_tools(client, tool_registry)`
- Returns `(defs_dict, client)` — caller must close client when done

**Mirrors:** `benchmarks/tau2-bench/tools.py:144` — `setup_airline_tools`

### Step 3: Create `benchmarks/toolathlon/trajectory.py` — Trace Format Converter

**3a. `soteria_trace_to_toolathlon_messages(task_str, agent_result) -> list[dict]`**
- Converts Soteria `AgentResult.trace` (list of `TraceEvent`) into Toolathlon's `messages` format
- Starts with `{"role": "user", "content": task_str}`
- `Rule.CALL` events → `{"role": "assistant", "tool_calls": [{"id": uuid, "type": "function", "function": {"name": original_mcp_name, "arguments": json(args_dict)}}]}` followed by `{"role": "tool", "tool_call_id": ..., "content": json(result)}`
- `Rule.STEP` events → `{"role": "assistant", "content": ...}`
- Must reverse the name sanitization (use the name map from mcp_adapter)

**3b. `build_traj_log(task_bundle, agent_result, telemetry, name_map, status, termination_reason) -> dict`**
- Builds the complete `traj_log.json` structure that `container_eval.py` reads
- Fields: `config`, `status`, `messages`, `key_stats`, `termination_reason`, `tool_calls`
- `key_stats.tool_calls` = count of CALL events in trace
- `key_stats.interaction_turns` = 1 (Soteria runs in single-interaction mode)
- `key_stats.agent_llm_requests` = number of executor LLM calls (from telemetry)

**3c. `determine_status(agent_result, stop_tools, name_map) -> (str, str)`**
- Returns `(status, termination_reason)` tuple
- `"success"` + `"stop_tool"` if: agent called a stop tool (e.g., `claim_done`) in trace
- `"success"` + `"no_tool_call"` if: agent reached accepting state without calling stop tool
- `"max_turns_reached"` + `"max_turns"` if: max_steps exceeded
- `"failed"` + `"error"` otherwise

**Key Soteria file references:**
- `src/soteria/system.py` — `Rule` enum, `TraceEvent` dataclass
- `src/soteria/api/agent.py` — `AgentResult`, `Telemetry`

### Step 4: Create `benchmarks/toolathlon/host_agent_loop_soteria.py` — Toolathlon-Compatible Entry Point

This is invoked by Toolathlon's infrastructure (or manually) as the host-side agent loop.

**4a. `run_host_loop(args) -> int`**
- Load task bundle JSON from `--bundle_file`
- Extract `task_str`, `host_paths`, `stop` config, `system_prompts`, `eval_config`
- Extract `max_turns` from `eval_config.global_task_config.max_turns`
- Create `ToolRegistry`, connect to MCP gateway at `--gateway_url`, register tools
- Store the MCP name ↔ sanitized name map
- Create `AgentLoop` with:
  - `tool_registry` = populated registry
  - `plan_registry` = empty `PlanRegistry()`
  - `policy_desc` = `system_prompts.agent` from bundle (or `"Complete the task using available tools."`)
  - `specs` = `[]` (no formal specs for Toolathlon)
  - `verify` = `True` (still verify FSM well-formedness)
  - `planner_lm` / `executor_lm` = from `--model` via `create_lm()`
- Run `agent_loop.run(task=task_str, max_steps=max_turns)`
- Determine status and termination reason
- Build trajectory log via `build_traj_log()`
- Write to `host_paths.log_file`
- Close MCP client
- Return 0 if success, 1 otherwise

**4b. `main()`**
- `argparse`: `--bundle_file` (required), `--gateway_url` (required), `--gateway_server_name` (default `"gw"`), `--model` (required), `--api_key`, `--debug`
- Calls `run_host_loop(args)`

**Invocation (standalone):**
```bash
python benchmarks/toolathlon/host_agent_loop_soteria.py \
  --bundle_file /path/to/task_bundle.json \
  --gateway_url http://127.0.0.1:10086/sse \
  --model anthropic/claude-sonnet-4-20250514
```

### Step 5: Create `benchmarks/toolathlon/run_eval.py` — Batch Evaluation Harness

For running multiple tasks without the full Toolathlon Docker orchestration.

**5a. `run_single_task(task_name, gateway_url, model, output_dir, plan_retries, max_steps) -> dict`**
- Creates fresh `ToolRegistry` (Z3 sorts are C-level globals — can't share across tasks)
- Connects to gateway, registers tools
- Creates `AgentLoop`, runs task
- Returns result dict with status, telemetry, errors

**5b. `main()`**
- `argparse`: `--tasks` (JSON file or comma-separated names), `--gateway_url`, `--gateway_map` (JSON: task_id→URL), `--model`, `--output`, `--workers` (parallel count), `--plan_retries`, `--max_exec_steps`
- Sequential mode: iterate tasks one by one
- Parallel mode: `ThreadPoolExecutor(max_workers=N)` — each thread gets its own ToolRegistry, AgentLoop, MCPGatewayClient
- Writes aggregated results JSON with per-task status

### Step 6: Add `benchmarks/toolathlon/requirements.txt`

```
httpx>=0.27
```

Do NOT add to core `pyproject.toml` — Toolathlon integration is optional.

### Step 7: Create `benchmarks/toolathlon/README.md`

Document:
- Prerequisites (Docker/Podman, Toolathlon image, `httpx`)
- Quick start: run a single task
- Full evaluation: all 108 tasks
- How the MCP adapter works (architecture diagram)
- Comparison with tau2-bench integration

---

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Result type for MCP tools | `str` | MCP returns unstructured JSON; `str` (Z3 StringSort) constrains nothing, avoids spurious verification failures |
| Async→sync bridge | Background daemon thread with `run_coroutine_threadsafe` | Amortizes event loop cost; isolated from DSPy async; predictable |
| Tool name sanitization | Replace `-` with `_`, store bidirectional map | Python identifiers can't have hyphens; trajectory output needs original MCP names |
| Per-task ToolRegistry | Yes (fresh per task) | Z3 sorts are C-level global state; sharing causes collisions in parallel |
| Formal specs | None initially | Toolathlon has no domain policy to formalize; evaluation is by task completion |
| Pre-built sub-plans | None initially | 604 tools across 32 apps; can't pre-build without knowing task set |
| `mutates_state` | Heuristic from name prefix | Toolathlon doesn't annotate tools; prefix heuristic covers ~80% of real APIs |

## Files to Modify in Soteria Core

**None.** The integration is entirely additive — all new files under `benchmarks/toolathlon/`.

## Verification Plan

1. **Unit test `mcp_adapter.py`**: Mock SSE responses, verify `discover_tools` parses correctly, `call_tool` returns expected types, `register_mcp_tools` produces valid ToolDefs with correct param types
2. **Unit test `trajectory.py`**: Create a mock `AgentResult` with CALL/STEP events, verify output matches Toolathlon's `traj_log.json` schema
3. **Integration test (single task)**: Deploy one Toolathlon container, run `host_agent_loop_soteria.py`, verify:
   - Tools discovered and registered
   - Plan generated and verified
   - Execution completes (success or halted)
   - `traj_log.json` written and parseable by `container_eval.py`
4. **Parallel test**: Run 3 tasks with `--workers 3`, verify no Z3 sort collisions or MCP session conflicts
