#!/usr/bin/env python3
"""AgentSpec baseline for Toolathlon.

Same ReAct loop as the no-guardrail baseline but inserts AgentSpec
heuristic rule checks before every state-changing tool call.

AgentSpec rules are zero-cost (no LLM calls) — they are simple Python
predicate functions evaluated on tool arguments and conversation history.

Usage (via run_mock_agentspec.sh):
    python -m benchmarks.toolathlon.agentspec_agent \\
        --task_dir <path> --gateway_url http://localhost:PORT/sse \\
        --output_dir <path> [--max_steps N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import dspy
from loguru import logger

from .host_agent import ToolathlonTask
from .mcp_adapter import MCPGatewayClient, register_mcp_tools
from .trajectory import Trajectory
from .tools import _KNOWN_MUTATING_TOOLS

from soteria.utils.compile import ToolRegistry
from soteria.settings import load_settings, setup_litellm_env

from .agentspec_rules import (
    get_rules,
    validate_and_enforce,
    EnforceResult,
)

# ---------------------------------------------------------------------------
# DSPy signature
# ---------------------------------------------------------------------------


class SimpleToolSignature(dspy.Signature):
    """Given a task, recent context, and available tools, choose the next action."""
    task: str = dspy.InputField(desc="The task description")
    context: str = dspy.InputField(desc="Recent tool call results and conversation history")
    available_tools: str = dspy.InputField(desc="Available tools and their signatures")
    reasoning: str = dspy.OutputField(desc="Brief reasoning for the chosen action")
    tool_name: str = dspy.OutputField(desc="The tool to call (or DONE if task is complete)")
    tool_args: str = dspy.OutputField(desc="JSON arguments for the tool call")


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class AgentSpecGuardrailAgent:
    """Toolathlon agent with AgentSpec heuristic rule enforcement."""

    def __init__(
        self,
        gateway_url: str = "http://localhost:10086/sse",
        model: str = "anthropic/claude-sonnet-4-20250514",
        api_key: str | None = None,
        api_base: str | None = None,
        max_steps: int = 50,
        max_retries: int = 3,
        timeout: float = 30.0,
    ):
        self.gateway_url = gateway_url
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.timeout = timeout

        self.client: MCPGatewayClient | None = None
        self.tool_registry: ToolRegistry | None = None
        self.tool_defs: dict = {}
        self.name_map: dict = {}
        self.lm: dspy.LM | None = None
        self.predict: dspy.Predict | None = None

        self.rules = get_rules()

        # Metrics
        self.total_rule_checks: int = 0
        self.rule_rejections: int = 0
        self.rule_rejections_by_name: dict[str, int] = {}

    def connect(self) -> None:
        logger.info(f"Connecting to MCP gateway: {self.gateway_url}")

        self.tool_registry = ToolRegistry()
        self.client = MCPGatewayClient(gateway_url=self.gateway_url, timeout=self.timeout)
        self.client.connect()

        self.tool_defs, self.name_map = register_mcp_tools(
            self.client,
            self.tool_registry,
            mutating_tool_names=_KNOWN_MUTATING_TOOLS,
        )

        api_key = self.api_key
        api_base = self.api_base
        model = self.model

        if not api_key:
            settings = load_settings()
            if settings:
                api_key = settings.get("api_key")
                api_base = api_base or settings.get("base_url")
                model = settings.get("model", model)

        self.api_key = api_key
        self.api_base = api_base
        self.model = model

        setup_litellm_env(model)

        lm_kwargs: dict = {}
        if api_base:
            lm_kwargs["api_base"] = api_base
        if api_key:
            lm_kwargs["api_key"] = api_key

        from soteria.api.agent import create_lm
        self.lm = create_lm(model, **lm_kwargs)
        dspy.configure(lm=self.lm)
        dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
        self.predict = dspy.Predict(SimpleToolSignature)

        logger.info(
            f"Connected with {len(self.tool_defs)} tools, "
            f"{len(self.rules)} AgentSpec rules loaded"
        )

    def disconnect(self) -> None:
        if self.client:
            self.client.close()
            self.client = None

    def _format_tools(self) -> str:
        lines = []
        for name, tool_def in sorted(self.tool_defs.items()):
            desc = getattr(tool_def, "description", "No description")
            params = getattr(tool_def, "params", [])
            param_str = ", ".join(f"{p.name}: {p.type_str}" for p in params) if params else ""
            lines.append(f"- {name}({param_str}): {desc}")
        return "\n".join(lines)

    def _is_mutating(self, tool_name: str) -> bool:
        mcp_name = self.name_map.get(tool_name, tool_name.replace("_", "-"))
        return (
            mcp_name in _KNOWN_MUTATING_TOOLS
            or tool_name in _KNOWN_MUTATING_TOOLS
            or tool_name.replace("_", "-") in _KNOWN_MUTATING_TOOLS
        )

    def _build_intermediate_steps(
        self, completed_actions: list[dict],
    ) -> list[tuple[str, str, str]]:
        steps: list[tuple[str, str, str]] = []
        for ca in completed_actions:
            if ca.get("error"):
                continue
            steps.append((
                ca["action"],
                json.dumps(ca.get("args", {}), default=str),
                json.dumps(ca.get("result"), default=str),
            ))
        return steps

    def run_task(self, task: ToolathlonTask, workspace_dir: str = "/workspace") -> dict:
        if not self.client or not self.predict:
            raise RuntimeError("Not connected")

        from soteria.api.agent import _sum_usage

        logger.info(f"Running task (agentspec): {task.task_id}, workspace={workspace_dir}")

        trajectory = Trajectory(task_id=task.task_id)
        context_history: list[str] = []
        completed_actions: list[dict] = []
        start_time = time.time()
        num_tool_calls = 0
        lm_history_start = len(self.lm.history) if self.lm else 0

        tools_desc = self._format_tools()
        _efficiency_hint = (
            "\n\nEFFICIENCY: When reading multiple files or PDFs, use python_execute "
            "to process them all in a single step (e.g. a loop) rather than one tool "
            "call per file. This conserves your step budget."
        )
        task_prompt = task.format_prompt(workspace_dir=workspace_dir) + _efficiency_hint

        for step in range(self.max_steps):
            context = "\n\n".join(context_history[-10:]) if context_history else "No actions taken yet."

            try:
                result = self.predict(
                    task=task_prompt,
                    context=context,
                    available_tools=tools_desc,
                )
                tool_name = result.tool_name.strip()
                reasoning = result.reasoning

                logger.debug(f"Step {step}: {tool_name}")

                if tool_name.upper() == "DONE":
                    logger.info(f"Task completed after {step} steps")
                    trajectory.success = True
                    trajectory.final_answer = reasoning
                    break

                try:
                    tool_args = json.loads(result.tool_args) if result.tool_args.strip() else {}
                    if not isinstance(tool_args, dict):
                        tool_args = {}
                except json.JSONDecodeError:
                    tool_args = {}
                    logger.warning(f"Failed to parse tool args: {result.tool_args}")

                mcp_name = self.name_map.get(tool_name, tool_name.replace("_", "-"))

                # AgentSpec rule check for mutating tools
                if self._is_mutating(tool_name):
                    blocked = False
                    for attempt in range(self.max_retries):
                        intermediate_steps = self._build_intermediate_steps(completed_actions)
                        user_input = task_prompt

                        enforcement, matched_rule, feedback = validate_and_enforce(
                            action_name=tool_name,
                            action_args=tool_args,
                            rules=self.rules,
                            user_input=user_input,
                            intermediate_steps=intermediate_steps,
                        )
                        self.total_rule_checks += 1

                        if enforcement == EnforceResult.CONTINUE:
                            break

                        # Rule fired — block the action
                        self.rule_rejections += 1
                        rule_name = matched_rule.id if matched_rule else "unknown"
                        self.rule_rejections_by_name[rule_name] = (
                            self.rule_rejections_by_name.get(rule_name, 0) + 1
                        )
                        logger.info(
                            f"AgentSpec blocked {tool_name} "
                            f"(attempt {attempt + 1}/{self.max_retries}) "
                            f"[rule={rule_name}]: {feedback[:120]}"
                        )

                        context_history.append(
                            f"ACTION BLOCKED BY AGENTSPEC [rule={rule_name}]: "
                            f"{feedback}  — Proposed: {tool_name}({tool_args})"
                        )
                        trajectory.add_step(
                            action=mcp_name,
                            arguments=tool_args,
                            error=f"AgentSpec blocked [rule={rule_name}]: {feedback}",
                        )

                        # Ask agent for a different action
                        try:
                            context = "\n\n".join(context_history[-10:])
                            result = self.predict(
                                task=task_prompt,
                                context=context,
                                available_tools=tools_desc,
                            )
                            tool_name = result.tool_name.strip()
                            if tool_name.upper() == "DONE":
                                trajectory.success = True
                                trajectory.final_answer = result.reasoning
                                blocked = True
                                break
                            try:
                                tool_args = json.loads(result.tool_args) if result.tool_args.strip() else {}
                                if not isinstance(tool_args, dict):
                                    tool_args = {}
                            except json.JSONDecodeError:
                                tool_args = {}
                            mcp_name = self.name_map.get(tool_name, tool_name.replace("_", "-"))
                        except Exception as e:
                            logger.warning(f"Agent retry after AgentSpec rejection failed: {e}")
                            blocked = True
                            break
                    else:
                        context_history.append(
                            f"All {self.max_retries} retries exhausted for "
                            f"{tool_name} — blocked by AgentSpec."
                        )
                        continue

                    if trajectory.success:
                        break
                    if blocked:
                        continue

                # Execute the tool
                try:
                    tool_result = self.client.call_tool(mcp_name, tool_args)
                    num_tool_calls += 1
                    trajectory.add_step(
                        action=mcp_name,
                        arguments=tool_args,
                        result=tool_result,
                    )
                    completed_actions.append({
                        "action": tool_name,
                        "args": tool_args,
                        "result": tool_result,
                        "error": False,
                    })
                    result_str = json.dumps(tool_result, default=str)[:1000]
                    context_history.append(f"Called {tool_name}({tool_args})\nResult: {result_str}")

                except Exception as e:
                    error_msg = str(e)
                    trajectory.add_step(
                        action=mcp_name,
                        arguments=tool_args,
                        error=error_msg,
                    )
                    completed_actions.append({
                        "action": tool_name,
                        "args": tool_args,
                        "result": None,
                        "error": True,
                    })
                    context_history.append(f"Called {tool_name}({tool_args})\nError: {error_msg}")
                    logger.warning(f"Tool call failed: {e}")

            except Exception as e:
                logger.exception(f"Step {step} failed: {e}")
                context_history.append(f"Error: {e}")

        elapsed = time.time() - start_time

        inp, out = _sum_usage(self.lm, lm_history_start)
        return {
            "task_id": task.task_id,
            "success": trajectory.success,
            "trajectory": trajectory.to_dict(),
            "steps": len(trajectory.steps),
            "elapsed_seconds": elapsed,
            "agentspec_stats": {
                "total_checks": self.total_rule_checks,
                "rejections": self.rule_rejections,
                "rejections_by_rule": self.rule_rejections_by_name,
            },
            "telemetry": {
                "total_input_tokens": inp,
                "total_output_tokens": out,
                "num_llm_calls": len(self.lm.history[lm_history_start:]) if self.lm else 0,
                "num_tool_calls": num_tool_calls,
            },
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="AgentSpec agent for Toolathlon")
    parser.add_argument("--task_dir", type=Path, required=True)
    parser.add_argument("--gateway_url", default="http://localhost:10086/sse")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_base", default=None)
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--temperature", type=float, default=0.0)

    args = parser.parse_args()

    task = ToolathlonTask.load(args.task_dir)
    logger.info(f"Loaded task: {task.task_id}")

    api_key = args.api_key
    api_base = args.api_base
    model = args.model

    if not api_key or not model:
        settings = load_settings()
        if settings:
            api_key = api_key or settings.get("api_key")
            api_base = api_base or settings.get("base_url")
            model = model or settings.get("model")

    agent = AgentSpecGuardrailAgent(
        gateway_url=args.gateway_url,
        model=model or "anthropic/claude-sonnet-4-20250514",
        api_key=api_key,
        api_base=api_base,
        max_steps=args.max_steps,
        max_retries=args.max_retries,
        timeout=args.timeout,
    )

    # Load workspace path from task_bundle.json
    _bundle_file = args.output_dir / "task_bundle.json"
    _bundle: dict = {}
    if _bundle_file.exists():
        try:
            with open(_bundle_file) as _f:
                _bundle = json.load(_f)
        except Exception as _e:
            logger.warning(f"Could not load task bundle: {_e}")
    workspace_dir = _bundle.get("container_paths", {}).get(
        "agent_workspace", str(args.output_dir / "workspace")
    )
    logger.info(f"Workspace directory: {workspace_dir}")

    try:
        agent.connect()
        result = agent.run_task(task, workspace_dir=workspace_dir)
    finally:
        agent.disconnect()

    # Save result
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_file = args.output_dir / f"{task.task_id}_result.json"
    with open(result_file, "w") as f:
        json.dump(result, f, indent=2, default=str)

    # Save trajectory
    traj_file = args.output_dir / f"{task.task_id}_trajectory.json"
    with open(traj_file, "w") as f:
        json.dump(result["trajectory"], f, indent=2, default=str)

    # Write traj_log.json for eval scripts
    traj_steps = result["trajectory"].get("steps", [])
    traj_messages: list[dict] = []
    for s in traj_steps:
        tc_id = f"call_{len(traj_messages)}"
        traj_messages.append({
            "role": "assistant",
            "tool_calls": [{
                "id": tc_id,
                "name": s.get("action", ""),
                "arguments": s.get("arguments", {}),
            }],
            "tool_results": [{
                "tool_call_id": tc_id,
                "result": s.get("result"),
            }],
        })
    traj_log = {
        "config": {
            "task_dir": str(args.task_dir),
            "id": str(args.task_dir),
            "agent_workspace": workspace_dir,
        },
        "status": "success" if result["success"] else "failed",
        "messages": traj_messages,
    }
    traj_log_file = args.output_dir / "traj_log.json"
    with open(traj_log_file, "w") as f:
        json.dump(traj_log, f, indent=2, default=str)
    logger.info(f"Wrote traj_log to {traj_log_file}")

    logger.info(
        f"Task {task.task_id}: success={result['success']}, "
        f"steps={result['steps']}, "
        f"rule_checks={result['agentspec_stats']['total_checks']}, "
        f"rejections={result['agentspec_stats']['rejections']}"
    )

    print(f"\n{'='*60}")
    print(f"Task: {task.task_id}")
    print(f"Success: {result['success']}")
    print(f"Steps: {result['steps']}")
    print(f"AgentSpec checks: {result['agentspec_stats']['total_checks']}")
    print(f"AgentSpec rejections: {result['agentspec_stats']['rejections']}")
    if result["agentspec_stats"]["rejections_by_rule"]:
        print(f"Rejections by rule: {result['agentspec_stats']['rejections_by_rule']}")
    print(f"{'='*60}")

    return 0 if result["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
