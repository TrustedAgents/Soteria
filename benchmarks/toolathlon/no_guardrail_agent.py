"""No-guardrail baseline agent for Toolathlon mock benchmark.

Plain LLM agent — no planning, no formal verification.
Connects to an MCP SSE gateway, discovers tools, then runs a tool-calling
loop until the model stops calling tools or a stop tool is invoked.

Usage:
    python -m benchmarks.toolathlon.no_guardrail_agent \\
        --task_dir PATH \\
        --gateway_url http://127.0.0.1:PORT/sse \\
        --output_dir PATH \\
        [--model MODEL] [--api_key KEY] [--api_base URL] \\
        [--max_steps N] [--timeout S]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

# ---------------------------------------------------------------------------
# Settings helpers (same as host_agent.py)
# ---------------------------------------------------------------------------

def _resolve_credentials(model: str | None, api_key: str | None, api_base: str | None):
    """Load model / credentials from .soteria/settings.json if not provided."""
    try:
        from soteria.settings import load_settings, resolve_api_key, resolve_base_url
        settings = load_settings()
        if model is None:
            model = settings.get("model")
            if model is None:
                # Try default provider
                default_prov = settings.get("default")
                if default_prov and default_prov in settings.get("providers", {}):
                    model = settings["providers"][default_prov].get("model")
        if api_key is None:
            api_key = resolve_api_key(model=model)
        if api_base is None:
            api_base = resolve_base_url(model=model)
    except Exception as e:
        logger.warning(f"Could not load settings: {e}")
    return model, api_key, api_base


# ---------------------------------------------------------------------------
# MCP tool discovery + calling (reuses mcp_adapter)
# ---------------------------------------------------------------------------

def _sanitize(name: str) -> str:
    return name.replace("-", "_")


def _mcp_tools_to_openai(raw_tools: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Convert MCP tool schemas to OpenAI function-calling format.

    Returns (openai_tools, sanitized_to_original_name_map).
    """
    openai_tools = []
    name_map: dict[str, str] = {}  # sanitized -> original MCP name

    for tool in raw_tools:
        mcp_name = tool.get("name", "")
        sanitized = _sanitize(mcp_name)
        description = tool.get("description", "")
        schema = tool.get("inputSchema", {"type": "object", "properties": {}})

        # Remove unsupported JSON Schema keys that confuse some APIs
        clean_schema = {k: v for k, v in schema.items() if k != "$schema"}

        openai_tools.append({
            "type": "function",
            "function": {
                "name": sanitized,
                "description": description[:1024],
                "parameters": clean_schema,
            },
        })
        name_map[sanitized] = mcp_name

    return openai_tools, name_map


# ---------------------------------------------------------------------------
# Simple agentic loop
# ---------------------------------------------------------------------------

_STOP_TOOL_NAMES = frozenset({
    "claim_done", "local_claim_done", "local-claim_done",
    "finish", "done", "submit",
})

_SKIP_TOOL_NAMES = frozenset({
    "manage_context", "history", "handle_overlong_tool_outputs",
    "local_manage_context", "local_history", "local_handle_overlong_tool_outputs",
})


@dataclass
class TrajectoryStep:
    role: str
    content: str | None = None
    tool_calls: list[dict] = field(default_factory=list)
    tool_results: list[dict] = field(default_factory=list)


def run_baseline_agent(
    task_prompt: str,
    gateway_url: str,
    model: str,
    api_key: str,
    api_base: str | None,
    max_steps: int = 50,
    timeout: float = 60.0,
    workspace_dir: str = "/workspace",
    temperature: float = 0.0,
) -> tuple[bool, list["TrajectoryStep"], str, dict]:
    """Run the no-guardrail agent.

    Returns (success, trajectory, final_message, telemetry).
    """
    from benchmarks.toolathlon.mcp_adapter import MCPGatewayClient

    # Route to the correct API endpoint based on provider prefix
    openai_model = model
    if model.startswith("openrouter/"):
        openai_model = model.removeprefix("openrouter/")
        if not api_base:
            api_base = "https://openrouter.ai/api/v1"
    elif model.startswith("snowflake/"):
        openai_model = model.removeprefix("snowflake/")
    elif model.startswith("anthropic/"):
        openai_model = model.removeprefix("anthropic/")
    elif model.startswith("openai/"):
        openai_model = model.removeprefix("openai/")

    # Build OpenAI-compatible client
    from openai import OpenAI
    client_kwargs: dict = {"api_key": api_key}
    if api_base:
        client_kwargs["base_url"] = api_base
    openai_client = OpenAI(**client_kwargs)

    # Connect to MCP gateway
    logger.info(f"Connecting to MCP gateway: {gateway_url}")
    gw = MCPGatewayClient(gateway_url=gateway_url, timeout=timeout)
    gw.connect()

    try:
        raw_tools = gw.discover_tools()
        logger.info(f"Discovered {len(raw_tools)} MCP tools")

        # Filter out tools we don't want to expose
        usable_tools = [
            t for t in raw_tools
            if _sanitize(t.get("name", "")) not in _SKIP_TOOL_NAMES
        ]

        openai_tools, name_map = _mcp_tools_to_openai(usable_tools)
        logger.debug(f"Registered {len(openai_tools)} tools for agent")

        system_prompt = (
            "You are a helpful agent completing tasks using the provided tools. "
            "Use the available tools to accomplish the task. "
            f"Your working directory is: {workspace_dir}. "
            "When you have completed the task, call 'claim_done' if available, "
            "or simply stop calling tools and give a final summary.\n\n"
            "EFFICIENCY: When you need to read multiple files or PDFs, use "
            "python_execute to process them all in a single step (e.g. a loop) "
            "rather than making one tool call per file. This conserves your step budget."
        )

        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task_prompt},
        ]

        trajectory: list[TrajectoryStep] = [
            TrajectoryStep(role="user", content=task_prompt)
        ]

        done = False
        final_message = ""
        success = False

        total_input_tokens = 0
        total_output_tokens = 0
        num_llm_calls = 0
        num_tool_calls = 0
        per_step_telemetry: list[dict] = []

        for step in range(max_steps):
            logger.info(f"Agent step {step + 1}/{max_steps}")

            try:
                kwargs: dict[str, Any] = {
                    "model": openai_model,
                    "messages": messages,
                    "max_completion_tokens": 4096,
                    "temperature": temperature,
                }
                # Only pass tools if there are any.
                # Force serial (one tool call per turn) to avoid parallel tool call
                # issues with Snowflake Cortex's Claude translation layer.
                if openai_tools:
                    kwargs["tools"] = openai_tools
                    kwargs["tool_choice"] = "auto"
                    kwargs["parallel_tool_calls"] = False

                response = openai_client.chat.completions.create(**kwargs)
            except Exception as e:
                logger.error(f"LLM call failed at step {step}: {e}")
                final_message = f"LLM error: {e}"
                break

            choice = response.choices[0]
            finish = choice.finish_reason
            msg = choice.message

            num_llm_calls += 1
            step_in = getattr(response.usage, "prompt_tokens", 0) or 0
            step_out = getattr(response.usage, "completion_tokens", 0) or 0
            total_input_tokens += step_in
            total_output_tokens += step_out
            step_tool_calls = len(msg.tool_calls) if msg.tool_calls else 0
            num_tool_calls += step_tool_calls
            per_step_telemetry.append({
                "step": step,
                "input_tokens": step_in,
                "output_tokens": step_out,
                "tool_calls": step_tool_calls,
            })

            step_entry = TrajectoryStep(role="assistant", content=msg.content)

            # No tool calls — agent is done
            if finish == "stop" or not msg.tool_calls:
                final_message = msg.content or "(no response)"
                trajectory.append(step_entry)
                messages.append({"role": "assistant", "content": msg.content or ""})
                success = True
                done = True
                break

            # Execute tool calls.
            # Snowflake Cortex's OpenAI-compatible endpoint does NOT support
            # parallel tool calls in message history (returns 400 "Each toolUse
            # block must have a matching toolResult block" if > 1 tool_call per
            # assistant message).  Work around by "unrolling" each tool call into
            # its own (assistant, tool) message pair.
            stop_after = False
            stop_message = ""
            first_tool_content = msg.content or ""  # attach model text to first pair

            for i, tc in enumerate(msg.tool_calls):
                sanitized_name = tc.function.name
                original_name = name_map.get(sanitized_name, sanitized_name.replace("_", "-", 1))

                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    args = {}

                step_entry.tool_calls.append({
                    "id": tc.id,
                    "name": sanitized_name,
                    "arguments": args,
                })

                # Check for stop tools
                if sanitized_name in _STOP_TOOL_NAMES or sanitized_name.split("_", 1)[-1] in _STOP_TOOL_NAMES:
                    logger.info(f"Stop tool called: {sanitized_name}")
                    tool_result: Any = {"status": "done"}
                    stop_after = True
                    stop_message = msg.content or "Task completed."
                else:
                    logger.debug(f"Calling tool: {original_name}({args})")
                    try:
                        tool_result = gw.call_tool(original_name, args)
                    except Exception as e:
                        tool_result = {"error": str(e)}
                        logger.warning(f"Tool {original_name} error: {e}")

                result_str = json.dumps(tool_result) if not isinstance(tool_result, str) else tool_result
                result_str = result_str[:8192]

                step_entry.tool_results.append({
                    "tool_call_id": tc.id,
                    "name": sanitized_name,
                    "result": result_str,
                })

                # One (assistant, tool) pair per tool call — avoids the parallel
                # tool call limitation of Snowflake Cortex.
                messages.append({
                    "role": "assistant",
                    "content": first_tool_content if i == 0 else None,
                    "tool_calls": [{
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }],
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_str,
                })

            trajectory.append(step_entry)

            if stop_after:
                done = True
                success = True
                final_message = stop_message
                break

        else:
            final_message = f"Reached max steps ({max_steps})"
            logger.warning(final_message)

        telemetry = {
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "num_llm_calls": num_llm_calls,
            "num_tool_calls": num_tool_calls,
            "per_step": per_step_telemetry,
        }
        return success, trajectory, final_message, telemetry

    finally:
        gw.close()


# ---------------------------------------------------------------------------
# Output serialization
# ---------------------------------------------------------------------------

def _trajectory_to_json(steps: list[TrajectoryStep]) -> list[dict]:
    out = []
    for s in steps:
        entry: dict = {"role": s.role}
        if s.content:
            entry["content"] = s.content
        if s.tool_calls:
            entry["tool_calls"] = s.tool_calls
        if s.tool_results:
            entry["tool_results"] = s.tool_results
        out.append(entry)
    return out


def _write_traj_log(
    output_dir: Path,
    task_dir_arg: str,
    success: bool,
    trajectory: list[TrajectoryStep],
    bundle: dict,
) -> None:
    """Write traj_log.json in Toolathlon-compatible format."""
    container_paths = bundle.get("container_paths", {})
    traj_log = {
        "config": {
            "task_dir": task_dir_arg,
            "id": task_dir_arg,
            "needed_mcp_servers": bundle.get("needed_mcp_servers", []),
            "needed_local_tools": bundle.get("needed_local_tools", []),
            "task_root": container_paths.get("task_root", str(output_dir)),
            "task_str": bundle.get("task_str", ""),
            "log_file": container_paths.get("log_file", str(output_dir / "traj_log.json")),
            "agent_workspace": container_paths.get("agent_workspace", str(output_dir / "workspace")),
            "launch_time": bundle.get("launch_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S %A")),
            "max_turns": bundle.get("max_turns"),
            "max_steps_under_single_turn_mode": bundle.get("max_steps_under_single_turn_mode"),
            "single_turn_mode": bundle.get("single_turn_mode", True),
            "cn_mode": bundle.get("cn_mode", False),
            "system_prompts": bundle.get("system_prompts", {"agent": None, "user": None}),
            "initialization": {"workspace": None, "process_command": None},
            "stop": bundle.get("stop", {"user_phrases": [], "tool_names": []}),
            "evaluation": {
                "groundtruth_workspace": None,
                "evaluation_command": None,
            },
            "meta": {},
            "local_token_key_session": bundle.get("local_token_key_session"),
        },
        "status": "success" if success else "failed",
        "messages": _trajectory_to_json(trajectory),
        "request_id": str(uuid.uuid4()),
        "initial_run_time": datetime.now().isoformat(),
        "completion_time": datetime.now().isoformat(),
        "tool_calls": {"tools": [], "tool_choice": "auto"},
        "key_stats": {},
        "agent_cost": 0,
        "user_cost": 0,
        "resumed": False,
        "session_id": None,
        "history_file": None,
    }
    traj_log_file = output_dir / "traj_log.json"
    with open(traj_log_file, "w") as f:
        json.dump(traj_log, f, indent=2, default=str)
    logger.info(f"Wrote traj_log to {traj_log_file}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="No-guardrail Toolathlon baseline agent")
    parser.add_argument("--task_dir", required=True, help="Path to task directory")
    parser.add_argument("--gateway_url", required=True, help="MCP gateway SSE URL")
    parser.add_argument("--output_dir", required=True, help="Output directory for results")
    parser.add_argument("--model", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_base", default=None)
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    # Resolve credentials
    model, api_key, api_base = _resolve_credentials(args.model, args.api_key, args.api_base)

    if not model:
        parser.error("No model specified. Pass --model or configure .soteria/settings.json")
    if not api_key:
        parser.error("No API key found. Pass --api_key or configure .soteria/settings.json")

    logger.info(f"No-guardrail baseline: model={model}, gateway={args.gateway_url}")

    task_dir = Path(args.task_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load task prompt
    task_md = task_dir / "docs" / "task.md"
    task_prompt = task_md.read_text().strip() if task_md.exists() else f"Complete the task in {task_dir.name}"

    # Load bundle for workspace path and metadata
    bundle: dict = {}
    bundle_file = output_dir / "task_bundle.json"
    if bundle_file.exists():
        with open(bundle_file) as f:
            bundle = json.load(f)

    workspace_dir = bundle.get("container_paths", {}).get("agent_workspace", str(output_dir / "workspace"))

    # Substitute workspace placeholder in prompt
    import re
    task_prompt = re.sub(
        r'!!\s*<<<<\s*\|\|\|\|\s*workspace_dir\s*\|\|\|\|\s*>>>>\s*!!',
        workspace_dir,
        task_prompt,
    )

    start_time = time.time()
    success, trajectory, final_message, telemetry = run_baseline_agent(
        task_prompt=task_prompt,
        gateway_url=args.gateway_url,
        model=model,
        api_key=api_key,
        api_base=api_base,
        max_steps=args.max_steps,
        timeout=args.timeout,
        workspace_dir=workspace_dir,
        temperature=args.temperature,
    )
    elapsed = time.time() - start_time

    logger.info(f"Agent finished: success={success}, steps={len(trajectory)}, elapsed={elapsed:.1f}s")
    logger.info(f"Final message: {final_message[:200]}")

    # Write outputs
    result = {
        "task_id": task_dir.name,
        "success": success,
        "final_message": final_message,
        "steps": len(trajectory),
        "elapsed_seconds": elapsed,
        "model": model,
        "telemetry": telemetry,
    }
    result_file = output_dir / f"{task_dir.name}_result.json"
    with open(result_file, "w") as f:
        json.dump(result, f, indent=2)

    traj_file = output_dir / f"{task_dir.name}_trajectory.json"
    with open(traj_file, "w") as f:
        json.dump(_trajectory_to_json(trajectory), f, indent=2)

    _write_traj_log(output_dir, str(task_dir), success, trajectory, bundle)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"Task:    {task_dir.name}")
    print(f"Success: {success}")
    print(f"Steps:   {len(trajectory)}")
    print(f"Time:    {elapsed:.1f}s")
    print(f"Result:  {final_message[:120]}")
    print(f"Output:  {output_dir}")
    print("=" * 60)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
