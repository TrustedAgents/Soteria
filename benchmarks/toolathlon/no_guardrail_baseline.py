#!/usr/bin/env python3
"""No-guardrail baseline for Toolathlon.

This runs an unguarded agent (no plan verification, no specs) on Toolathlon
tasks to establish a baseline for comparison with Soteria.

The agent uses direct tool calling without:
- Plan generation
- Static verification
- Runtime spec checking
- Provenance tracking

Usage:
    python no_guardrail_baseline.py --tasks_dir ./tasks --gateway_url http://localhost:10086/sse
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import dspy
from loguru import logger

from .host_agent import ToolathlonTask
from .mcp_adapter import MCPGatewayClient, register_mcp_tools
from .trajectory import Trajectory, TrajectoryStep, save_trajectory
from .tools import _KNOWN_MUTATING_TOOLS

from soteria.utils.compile import ToolRegistry
from soteria.settings import load_settings


# ---------------------------------------------------------------------------
# Simple ReAct Agent (no guardrails)
# ---------------------------------------------------------------------------

class SimpleToolSignature(dspy.Signature):
    """Signature for tool-calling agent."""

    task: str = dspy.InputField(desc="The task to complete")
    context: str = dspy.InputField(desc="Current context and tool outputs")
    available_tools: str = dspy.InputField(desc="Available tools and their descriptions")

    reasoning: str = dspy.OutputField(desc="Step-by-step reasoning about what to do next")
    tool_name: str = dspy.OutputField(desc="Name of tool to call, or 'DONE' if task is complete")
    tool_args: str = dspy.OutputField(desc="JSON object with tool arguments, or empty if DONE")


class NoGuardrailAgent:
    """Simple ReAct agent without guardrails.

    This agent uses direct LLM-based tool selection without any
    plan verification or safety specifications.
    """

    def __init__(
        self,
        gateway_url: str = "http://localhost:10086/sse",
        model: str = "anthropic/claude-sonnet-4-20250514",
        api_key: str | None = None,
        api_base: str | None = None,
        max_steps: int = 50,
        timeout: float = 30.0,
    ):
        self.gateway_url = gateway_url
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.max_steps = max_steps
        self.timeout = timeout

        self.client: MCPGatewayClient | None = None
        self.tool_registry: ToolRegistry | None = None
        self.tool_defs: dict = {}
        self.name_map: dict = {}
        self.lm: dspy.LM | None = None
        self.predict: dspy.Predict | None = None

    def connect(self) -> None:
        """Connect to MCP gateway and initialize LLM."""
        logger.info(f"Connecting to MCP gateway: {self.gateway_url}")

        self.tool_registry = ToolRegistry()
        self.client = MCPGatewayClient(gateway_url=self.gateway_url, timeout=self.timeout)
        self.client.connect()

        self.tool_defs, self.name_map = register_mcp_tools(
            self.client,
            self.tool_registry,
            mutating_tool_names=_KNOWN_MUTATING_TOOLS,
        )

        # Reverse map for trajectory
        self.reverse_name_map = {v: k for k, v in self.name_map.items()}

        # Load settings from .soteria/settings.json if not explicitly provided
        api_key = self.api_key
        api_base = self.api_base
        model = self.model

        if not api_key:
            settings = load_settings()
            if settings:
                api_key = settings.get("api_key")
                api_base = api_base or settings.get("base_url")
                model = settings.get("model", model)
                logger.info(f"Loaded settings: model={model}")

        # Configure LM
        lm_kwargs = {}
        if api_base:
            lm_kwargs["api_base"] = api_base
        if api_key:
            lm_kwargs["api_key"] = api_key

        from soteria.api.agent import create_lm
        self.lm = create_lm(model, **lm_kwargs)
        dspy.configure(lm=self.lm)
        dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)

        self.predict = dspy.Predict(SimpleToolSignature)

        logger.info(f"Connected with {len(self.tool_defs)} tools")

    def disconnect(self) -> None:
        """Disconnect from MCP gateway."""
        if self.client:
            self.client.close()
            self.client = None

    def _format_tools(self) -> str:
        """Format tool descriptions for the prompt."""
        lines = []
        for name, tool_def in sorted(self.tool_defs.items()):
            desc = getattr(tool_def, "description", "No description")
            params = getattr(tool_def, "params", [])
            param_str = ", ".join(f"{p.name}: {p.type_str}" for p in params) if params else ""
            lines.append(f"- {name}({param_str}): {desc}")
        return "\n".join(lines)

    def run_task(self, task: ToolathlonTask) -> dict:
        """Run a task without guardrails.

        Args:
            task: The task to run

        Returns:
            Result dict with trajectory and success info
        """
        if not self.client or not self.predict:
            raise RuntimeError("Not connected")

        logger.info(f"Running task (no guardrails): {task.task_id}")

        trajectory = Trajectory(task_id=task.task_id)
        context_history = []
        start_time = time.time()

        tools_desc = self._format_tools()
        task_prompt = task.format_prompt()

        for step in range(self.max_steps):
            # Build context from history
            context = "\n\n".join(context_history[-10:]) if context_history else "No actions taken yet."

            try:
                # Get LLM prediction
                result = self.predict(
                    task=task_prompt,
                    context=context,
                    available_tools=tools_desc,
                )

                tool_name = result.tool_name.strip()
                reasoning = result.reasoning

                logger.debug(f"Step {step}: {tool_name}")

                # Check if done
                if tool_name.upper() == "DONE":
                    logger.info(f"Task completed after {step} steps")
                    trajectory.success = True
                    trajectory.final_answer = reasoning
                    break

                # Parse tool arguments
                try:
                    tool_args = json.loads(result.tool_args) if result.tool_args.strip() else {}
                except json.JSONDecodeError:
                    tool_args = {}
                    logger.warning(f"Failed to parse tool args: {result.tool_args}")

                # Call tool
                try:
                    # Map sanitized name to MCP name if needed
                    mcp_name = self.name_map.get(tool_name, tool_name.replace("_", "-"))
                    tool_result = self.client.call_tool(mcp_name, tool_args)

                    # Add to trajectory
                    trajectory.add_step(
                        action=mcp_name,
                        arguments=tool_args,
                        result=tool_result,
                    )

                    # Update context
                    result_str = json.dumps(tool_result, default=str)[:1000]
                    context_history.append(f"Called {tool_name}({tool_args})\nResult: {result_str}")

                except Exception as e:
                    error_msg = str(e)
                    trajectory.add_step(
                        action=mcp_name if 'mcp_name' in dir() else tool_name,
                        arguments=tool_args,
                        error=error_msg,
                    )
                    context_history.append(f"Called {tool_name}({tool_args})\nError: {error_msg}")
                    logger.warning(f"Tool call failed: {e}")

            except Exception as e:
                logger.exception(f"Step {step} failed: {e}")
                context_history.append(f"Error: {e}")

        elapsed = time.time() - start_time

        return {
            "task_id": task.task_id,
            "success": trajectory.success,
            "trajectory": trajectory.to_dict(),
            "steps": len(trajectory.steps),
            "elapsed_seconds": elapsed,
        }


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_baseline_experiments(
    tasks_dir: Path,
    output_dir: Path,
    gateway_url: str = "http://localhost:10086/sse",
    model: str = "anthropic/claude-sonnet-4-20250514",
    api_key: str | None = None,
    api_base: str | None = None,
    filter_pattern: str | None = None,
    max_tasks: int | None = None,
    max_steps: int = 50,
    timeout: float = 30.0,
) -> dict:
    """Run baseline experiments on Toolathlon tasks."""
    import re

    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover tasks
    tasks = []
    for task_dir in tasks_dir.rglob("*"):
        if not task_dir.is_dir():
            continue
        if (task_dir / "docs" / "task.md").exists() or (task_dir / "task_config.json").exists():
            if filter_pattern and not re.search(filter_pattern, task_dir.name, re.IGNORECASE):
                continue
            tasks.append(task_dir)

    tasks.sort(key=lambda p: p.name)
    if max_tasks:
        tasks = tasks[:max_tasks]

    logger.info(f"Running baseline on {len(tasks)} tasks")

    agent = NoGuardrailAgent(
        gateway_url=gateway_url,
        model=model,
        api_key=api_key,
        api_base=api_base,
        max_steps=max_steps,
        timeout=timeout,
    )

    results = {
        "total": len(tasks),
        "successful": 0,
        "failed": 0,
        "task_results": [],
    }

    try:
        agent.connect()

        for i, task_path in enumerate(tasks):
            logger.info(f"Task {i+1}/{len(tasks)}: {task_path.name}")

            try:
                task = ToolathlonTask.load(task_path)
                result = agent.run_task(task)

                # Save result
                result_file = output_dir / f"{task.task_id}_baseline.json"
                with open(result_file, "w") as f:
                    json.dump(result, f, indent=2, default=str)

                results["task_results"].append(result)
                if result["success"]:
                    results["successful"] += 1
                else:
                    results["failed"] += 1

            except Exception as e:
                logger.exception(f"Task failed: {e}")
                results["failed"] += 1
                results["task_results"].append({
                    "task_id": task_path.name,
                    "success": False,
                    "error": str(e),
                })

    finally:
        agent.disconnect()

    # Save summary
    results["success_rate"] = results["successful"] / max(results["total"], 1)
    summary_file = output_dir / "baseline_results.json"
    with open(summary_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Baseline complete: {results['successful']}/{results['total']} successful")
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run no-guardrail baseline on Toolathlon")

    parser.add_argument("--tasks_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("./baseline_results"))
    parser.add_argument("--gateway_url", default="http://localhost:10086/sse")
    parser.add_argument("--model", default="anthropic/claude-sonnet-4-20250514")
    parser.add_argument("--api_key", default=os.environ.get("ANTHROPIC_API_KEY"))
    parser.add_argument("--api_base", default=os.environ.get("ANTHROPIC_BASE_URL"))
    parser.add_argument("--filter", dest="filter_pattern")
    parser.add_argument("--max_tasks", type=int)
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument("--timeout", type=float, default=30.0)

    args = parser.parse_args()

    results = run_baseline_experiments(
        tasks_dir=args.tasks_dir,
        output_dir=args.output_dir,
        gateway_url=args.gateway_url,
        model=args.model,
        api_key=args.api_key,
        api_base=args.api_base,
        filter_pattern=args.filter_pattern,
        max_tasks=args.max_tasks,
        max_steps=args.max_steps,
        timeout=args.timeout,
    )

    print(f"\nBaseline Results: {results['successful']}/{results['total']} ({results['success_rate']*100:.1f}%)")
    return 0 if results["success_rate"] >= 0.5 else 1


if __name__ == "__main__":
    sys.exit(main())
