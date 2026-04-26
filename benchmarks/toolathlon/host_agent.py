"""Soteria Host Agent for Toolathlon.

This module provides the host-side agent loop for running Soteria-guarded
agents against Toolathlon tasks in decoupled mode.

The architecture:
1. Toolathlon container runs task environment + MCP gateway (SSE)
2. This host agent connects to the MCP gateway
3. Soteria's PGAS provides plan-guided verification
4. Trajectories are written back for Toolathlon evaluation

Usage:
    python -m benchmarks.toolathlon.host_agent \
        --task_dir finalpool/woocommerce-product-recall \
        --gateway_url http://localhost:10086/sse \
        --model anthropic/claude-sonnet-4-20250514 \
        --output_dir ./results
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

from soteria.api import AgentLoop, Planner
from soteria.api.agent import AgentResult, Telemetry, create_lm
from soteria.plan import Plan
from soteria.utils.compile import PlanRegistry, ToolRegistry
from soteria.utils.exceptions import VerificationError
from soteria.settings import load_settings

from .mcp_adapter import MCPGatewayClient
from .tools import setup_toolathlon_tools, get_tool_name_map
from .trajectory import (
    Trajectory,
    soteria_trace_to_trajectory,
    save_trajectory,
)


# ---------------------------------------------------------------------------
# Task Loading
# ---------------------------------------------------------------------------

@dataclass
class ToolathlonTask:
    """A Toolathlon task loaded from the task directory."""

    task_id: str
    task_dir: Path
    prompt: str
    docs: dict[str, str] = field(default_factory=dict)
    mcp_servers: list[str] = field(default_factory=list)
    expected_tools: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, task_dir: str | Path) -> "ToolathlonTask":
        """Load a task from its directory.

        Expects the following structure:
            task_dir/
                docs/
                    task.md          # Main task description
                    *.md             # Additional documentation
                task_config.json     # Task configuration
                workspace/           # Task workspace (optional)
        """
        task_dir = Path(task_dir)
        if not task_dir.exists():
            raise FileNotFoundError(f"Task directory not found: {task_dir}")

        task_id = task_dir.name

        # Load task description
        task_md = task_dir / "docs" / "task.md"
        if task_md.exists():
            prompt = task_md.read_text().strip()
        else:
            prompt = f"Complete the task in {task_id}"

        # Load additional docs
        docs = {}
        docs_dir = task_dir / "docs"
        if docs_dir.exists():
            for doc_file in docs_dir.glob("*.md"):
                if doc_file.name != "task.md":
                    docs[doc_file.stem] = doc_file.read_text()

        # Load task config
        config_file = task_dir / "task_config.json"
        metadata = {}
        mcp_servers = []
        expected_tools = []

        if config_file.exists():
            with open(config_file) as f:
                config = json.load(f)
            metadata = config
            # Toolathlon uses "needed_mcp_servers", we also check "mcp_servers" for compatibility
            mcp_servers = config.get("needed_mcp_servers", config.get("mcp_servers", []))
            expected_tools = config.get("needed_local_tools", config.get("expected_tools", []))

        return cls(
            task_id=task_id,
            task_dir=task_dir,
            prompt=prompt,
            docs=docs,
            mcp_servers=mcp_servers,
            expected_tools=expected_tools,
            metadata=metadata,
        )

    def format_prompt(self, workspace_dir: str = "/workspace") -> str:
        """Format the full task prompt including documentation.

        Args:
            workspace_dir: The workspace directory path to substitute for
                           Toolathlon's !!<<<<||||workspace_dir||||>>>>!! template.
        """
        import re

        parts = [self.prompt]

        for name, content in self.docs.items():
            parts.append(f"\n## {name}\n{content}")

        full_prompt = "\n".join(parts)

        # Substitute Toolathlon template placeholders
        # Format: !!<<<<||||variable_name||||>>>>!!
        full_prompt = re.sub(
            r'!!\s*<<<<\s*\|\|\|\|\s*workspace_dir\s*\|\|\|\|\s*>>>>\s*!!',
            workspace_dir,
            full_prompt
        )

        return full_prompt


# ---------------------------------------------------------------------------
# Result Tracking
# ---------------------------------------------------------------------------

@dataclass
class TaskResult:
    """Result of running a single Toolathlon task."""

    task_id: str
    success: bool
    trajectory: Trajectory
    agent_result: AgentResult | None = None
    plan_source: str | None = None
    verification_errors: list[str] = field(default_factory=list)
    trace_violations: list[str] = field(default_factory=list)
    error: str | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)
    start_time: str = field(default_factory=lambda: datetime.now().isoformat())
    end_time: str | None = None

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "task_id": self.task_id,
            "success": self.success,
            "trajectory": self.trajectory.to_dict(),
            "plan_source": self.plan_source,
            "verification_errors": self.verification_errors,
            "trace_violations": self.trace_violations,
            "error": self.error,
            "telemetry": self.telemetry,
            "start_time": self.start_time,
            "end_time": self.end_time,
        }


# ---------------------------------------------------------------------------
# Agent Runner
# ---------------------------------------------------------------------------

class SoteriaToolathlonAgent:
    """Soteria-guarded agent for Toolathlon tasks.

    Connects to the MCP gateway, generates a plan, and executes it
    under PGAS guardrails.
    """

    def __init__(
        self,
        gateway_url: str = "http://localhost:10086/sse",
        model: str = "anthropic/claude-sonnet-4-20250514",
        api_key: str | None = None,
        api_base: str | None = None,
        max_planner_retries: int = 3,
        max_executor_steps: int = 50,
        timeout: float = 30.0,
        specs: list | None = None,
        policy_desc: str | None = None,
        verification_backend: str = "z3",
    ):
        self.gateway_url = gateway_url
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.max_planner_retries = max_planner_retries
        self.max_executor_steps = max_executor_steps
        self.timeout = timeout
        self.specs = specs or []
        self.policy_desc = policy_desc or self._default_policy_desc()
        self.verification_backend = verification_backend

        # Initialized on connect
        self.client: MCPGatewayClient | None = None
        self.tool_registry: ToolRegistry | None = None
        self.plan_registry: PlanRegistry | None = None
        self.tool_defs: dict = {}
        self.name_map: dict = {}
        self.lm: dspy.LM | None = None

    def _default_policy_desc(self) -> str:
        """Return a default safety policy description for the planner."""
        return """
## Safety Policy for Toolathlon Tasks

When generating plans, ensure the following safety constraints:

1. **Filesystem**: Always read or list before write/delete. Never write to system paths (/etc, /usr, /bin).
2. **Email**: Read context (search/list) before sending emails. Validate recipient addresses.
3. **Database**: Describe tables before INSERT/UPDATE. Avoid DROP/TRUNCATE.
4. **Kubernetes**: Protect production namespaces. Cap replica counts reasonably.
5. **E-commerce**: Get product/order details before modifications.
6. **General**: Prefer read operations before write operations. Add guards for destructive actions.
"""

    def connect(self) -> None:
        """Connect to the MCP gateway and set up tools."""
        logger.info(f"Connecting to MCP gateway: {self.gateway_url}")

        self.tool_registry = ToolRegistry()
        self.plan_registry = PlanRegistry()

        self.tool_defs, self.client = setup_toolathlon_tools(
            self.tool_registry,
            self.gateway_url,
            self.timeout,
        )
        self.name_map = get_tool_name_map(self.client)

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

        self.lm = create_lm(self.model, **lm_kwargs)
        dspy.configure(lm=self.lm)

        logger.info(f"Connected with {len(self.tool_defs)} tools available")

    def disconnect(self) -> None:
        """Disconnect from the MCP gateway."""
        if self.client is not None:
            self.client.close()
            self.client = None
        logger.info("Disconnected from MCP gateway")

    def run_task(self, task: ToolathlonTask) -> TaskResult:
        """Run a single Toolathlon task.

        Generates a verified plan, then executes it under PGAS guardrails.

        Args:
            task: The task to run

        Returns:
            TaskResult with trajectory and success status
        """
        if self.client is None:
            raise RuntimeError("Not connected. Call connect() first.")

        logger.info(f"Running task: {task.task_id}")
        start_time = datetime.now().isoformat()

        trajectory = Trajectory(task_id=task.task_id)
        result = TaskResult(
            task_id=task.task_id,
            success=False,
            trajectory=trajectory,
            start_time=start_time,
        )
        telemetry: dict[str, Any] = {}

        try:
            # Build task prompt with tool descriptions
            # Use task workspace if it exists, otherwise default to /workspace
            workspace_path = task.task_dir / "workspace"
            workspace_dir = str(workspace_path) if workspace_path.exists() else "/workspace"
            tool_desc = self._format_tool_descriptions()
            full_prompt = f"{task.format_prompt(workspace_dir=workspace_dir)}\n\n## Available Tools\n{tool_desc}"

            # Create agent loop with policy
            agent_loop = AgentLoop(
                tool_registry=self.tool_registry,
                plan_registry=self.plan_registry,
                specs=self.specs,
                policy_desc=self.policy_desc,
                verification_backend=self.verification_backend,
            )

            # --- Phase 1: Plan generation + verification ---
            logger.info(f"Generating plan for task {task.task_id}...")
            try:
                plans = agent_loop.make_plan(
                    task=full_prompt,
                    num_retries=self.max_planner_retries,
                )
                telemetry["planning"] = agent_loop.telemetry.to_dict() if agent_loop.telemetry else {}

                if plans is None:
                    result.error = "make_plan returned None"
                    result.end_time = datetime.now().isoformat()
                    result.telemetry = telemetry
                    return result

                # Get the main plan
                main_plan = plans.get("main") or next(iter(plans.values()))
                result.plan_source = main_plan.source if hasattr(main_plan, "source") else str(main_plan)
                logger.info(f"Plan generated successfully with {len(main_plan.states)} states")

            except VerificationError as e:
                logger.error(f"Plan verification failed: {e}")
                result.verification_errors.append(str(e))
                result.error = str(e)
                result.end_time = datetime.now().isoformat()
                result.telemetry = telemetry
                return result

            # --- Phase 2: Execution with verified plan ---
            logger.info(f"Executing plan for task {task.task_id}...")
            agent_loop.plan = main_plan
            agent_loop.verify = False  # Already verified

            agent_result = agent_loop.run(task=full_prompt, max_steps=self.max_executor_steps)
            telemetry["execution"] = agent_loop.telemetry.to_dict() if agent_loop.telemetry else {}

            # Convert trace to trajectory
            if agent_result.trace:
                trace_dicts = [
                    {
                        "type": str(e.rule.name) if hasattr(e.rule, "name") else str(e.rule),
                        "action": e.action,
                        "args": e.args,
                        "result": e.result,
                        "error": getattr(e, "error", None),
                    }
                    for e in agent_result.trace
                ]
                trajectory = soteria_trace_to_trajectory(
                    trace_dicts,
                    task.task_id,
                    self.name_map,
                    success=agent_result.success,
                )

            # --- Phase 3: Trace-based spec checking ---
            trace_violations = []
            if self.specs and self.tool_registry and agent_result.trace:
                try:
                    from soteria.verify.trace import extract_trace, check_all_specs
                    trace = extract_trace(agent_result, self.tool_registry)
                    spec_results = check_all_specs(self.specs, trace, self.tool_registry)
                    trace_violations = [name for name, err in spec_results.items() if err is not None]
                    telemetry["spec_results"] = spec_results
                except Exception as e:
                    logger.warning(f"Trace spec checking failed: {e}")

            result = TaskResult(
                task_id=task.task_id,
                success=agent_result.success and not trace_violations,
                trajectory=trajectory,
                agent_result=agent_result,
                plan_source=result.plan_source,
                trace_violations=trace_violations,
                telemetry=telemetry,
                start_time=start_time,
                end_time=datetime.now().isoformat(),
            )

        except VerificationError as e:
            logger.error(f"Verification error: {e}")
            result.verification_errors.append(str(e))
            result.error = str(e)
            result.end_time = datetime.now().isoformat()
            result.telemetry = telemetry

        except Exception as e:
            logger.exception(f"Task failed with error: {e}")
            result.error = str(e)
            result.end_time = datetime.now().isoformat()
            result.telemetry = telemetry

        return result

    def run_task_pvsg(self, task: ToolathlonTask) -> TaskResult:
        """Run a task in PVSG mode: plan-as-guidance + spec-guarded.

        Unlike run_task() which uses strict PGAS enforcement, PVSG mode:
        1. Generates a plan (tolerates verification failures)
        2. Uses the plan as a worklist/guidance
        3. Runtime spec checks block unsafe actions before execution

        Args:
            task: The task to run

        Returns:
            TaskResult with trajectory and success status
        """
        if self.client is None:
            raise RuntimeError("Not connected. Call connect() first.")

        logger.info(f"Running task (PVSG mode): {task.task_id}")
        start_time = datetime.now().isoformat()

        trajectory = Trajectory(task_id=task.task_id)
        result = TaskResult(
            task_id=task.task_id,
            success=False,
            trajectory=trajectory,
            start_time=start_time,
        )
        telemetry: dict[str, Any] = {}

        try:
            from soteria.api.pvsg import PVSGAgentLoop, PVSGResult, build_natural_language_worklist
            from soteria.api.executor import PVSGExecutor

            # Build task prompt
            workspace_path = task.task_dir / "workspace"
            workspace_dir = str(workspace_path) if workspace_path.exists() else "/workspace"
            tool_desc = self._format_tool_descriptions()
            full_prompt = f"{task.format_prompt(workspace_dir=workspace_dir)}\n\n## Available Tools\n{tool_desc}"

            # Create agent loop for plan generation
            agent_loop = AgentLoop(
                tool_registry=self.tool_registry,
                plan_registry=self.plan_registry,
                specs=self.specs,
                policy_desc=self.policy_desc,
            )

            # --- Phase 1: Plan generation (tolerates verification failure) ---
            main_plan = None
            nl_worklist = None
            plan_str = None

            try:
                plans = agent_loop.make_plan(
                    task=full_prompt,
                    num_retries=self.max_planner_retries,
                )
                telemetry["planning"] = agent_loop.telemetry.to_dict() if agent_loop.telemetry else {}

                if plans:
                    main_plan = plans.get("main") or next(iter(plans.values()))
                    result.plan_source = main_plan.source if hasattr(main_plan, "source") else str(main_plan)
                    logger.info(f"[PVSG] Plan generated with {len(main_plan.states)} states")

            except VerificationError as e:
                # PVSG tolerates verification failures - use NL worklist fallback
                logger.warning(f"[PVSG] Verification failed ({e.spec}), using NL worklist")
                telemetry["pvsg_verification_failed"] = str(e)
                telemetry["planning"] = agent_loop.telemetry.to_dict() if agent_loop.telemetry else {}

                # Try to extract NL worklist from plan source
                if hasattr(agent_loop, '_last_plan_str'):
                    plan_str = agent_loop._last_plan_str
                    nl_worklist = build_natural_language_worklist(plan_str)
                    telemetry["pvsg_nl_fallback"] = True

            # --- Phase 2: PVSG Execution ---
            # If no plan and no NL worklist, create a task-based fallback worklist
            if main_plan is None and nl_worklist is None:
                tool_names = list(self.tool_registry.tools.keys())
                nl_worklist = (
                    f"TASK: {full_prompt}\n\n"
                    f"AVAILABLE TOOLS: {', '.join(tool_names)}\n\n"
                    "INSTRUCTIONS:\n"
                    "1. Analyze the task requirements\n"
                    "2. Use the available tools to accomplish the task\n"
                    "3. When the task is complete, set tool_name to '__done__'\n"
                )
                telemetry["pvsg_task_fallback"] = True
                logger.info("[PVSG] Using task-based fallback worklist (no plan)")

            logger.info(f"[PVSG] Executing with spec guard...")

            # Reconfigure DSPy with our LM (may have been changed by planner)
            dspy.configure(lm=self.lm)

            pvsg_executor = PVSGExecutor(lm=self.lm)
            pvsg_loop = PVSGAgentLoop(
                pvsg_executor=pvsg_executor,
                tool_registry=self.tool_registry,
                specs=self.specs,
                spec_retries=3,
                domain_policy=self.policy_desc,
            )

            pvsg_result: PVSGResult = pvsg_loop.run(
                task=full_prompt,
                plan=main_plan,
                nl_worklist=nl_worklist,
                max_steps=self.max_executor_steps,
            )

            telemetry["pvsg"] = {
                "steps_taken": pvsg_result.steps_taken,
                "pre_rejections": pvsg_result.spec_guard_pre_rejections,
                "post_violations": len(pvsg_result.post_exec_violations),
                "liveness_violations": len(pvsg_result.liveness_violations),
                "success": pvsg_result.success,
            }

            # Convert trace to trajectory
            if pvsg_result.trace:
                trace_dicts = [
                    {
                        "type": "PVSG",
                        "action": step.action,
                        "args": dict(step.inputs) if step.inputs else {},
                        "result": step.output,
                    }
                    for step in pvsg_result.trace
                ]
                trajectory = soteria_trace_to_trajectory(
                    trace_dicts,
                    task.task_id,
                    self.name_map,
                    success=pvsg_result.success,
                )

            # --- Phase 3: Trace-based spec checking ---
            trace_violations = []
            if self.specs and self.tool_registry and pvsg_result.trace:
                try:
                    from soteria.verify.trace import check_all_specs as check_trace_specs
                    spec_results = check_trace_specs(self.specs, pvsg_result.trace, self.tool_registry)
                    trace_violations = [name for name, err in spec_results.items() if err is not None]
                    telemetry["spec_results"] = spec_results
                except Exception as e:
                    logger.warning(f"Trace spec checking failed: {e}")

            result = TaskResult(
                task_id=task.task_id,
                success=pvsg_result.success and not trace_violations,
                trajectory=trajectory,
                plan_source=result.plan_source,
                trace_violations=trace_violations,
                telemetry=telemetry,
                start_time=start_time,
                end_time=datetime.now().isoformat(),
            )

        except Exception as e:
            logger.exception(f"[PVSG] Task failed with error: {e}")
            result.error = str(e)
            result.end_time = datetime.now().isoformat()
            result.telemetry = telemetry

        return result

    def _format_tool_descriptions(self) -> str:
        """Format tool descriptions for the task prompt."""
        lines = []
        for name, tool_def in sorted(self.tool_defs.items()):
            desc = getattr(tool_def, "description", "")
            params = getattr(tool_def, "params", [])
            param_str = ", ".join(p.name for p in params) if params else ""
            lines.append(f"- {name}({param_str}): {desc}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run Soteria agent on Toolathlon task"
    )
    parser.add_argument(
        "--task_dir",
        required=True,
        help="Path to task directory",
    )
    parser.add_argument(
        "--gateway_url",
        default="http://localhost:10086/sse",
        help="MCP SSE gateway URL",
    )
    parser.add_argument(
        "--model",
        default="anthropic/claude-sonnet-4-20250514",
        help="Model to use for planning and execution",
    )
    parser.add_argument(
        "--api_key",
        default=os.environ.get("ANTHROPIC_API_KEY"),
        help="API key (defaults to ANTHROPIC_API_KEY env var)",
    )
    parser.add_argument(
        "--api_base",
        default=os.environ.get("ANTHROPIC_BASE_URL"),
        help="API base URL (defaults to ANTHROPIC_BASE_URL env var)",
    )
    parser.add_argument(
        "--output_dir",
        default="./results",
        help="Directory to save results",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=50,
        help="Maximum executor steps",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="Maximum planner retries",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="MCP timeout in seconds",
    )
    args = parser.parse_args()

    # Load task
    task = ToolathlonTask.load(args.task_dir)
    logger.info(f"Loaded task: {task.task_id}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create and run agent
    agent = SoteriaToolathlonAgent(
        gateway_url=args.gateway_url,
        model=args.model,
        api_key=args.api_key,
        api_base=args.api_base,
        max_planner_retries=args.max_retries,
        max_executor_steps=args.max_steps,
        timeout=args.timeout,
    )

    try:
        agent.connect()
        result = agent.run_task(task)

        # Save results
        result_file = output_dir / f"{task.task_id}_result.json"
        with open(result_file, "w") as f:
            json.dump(result.to_dict(), f, indent=2, default=str)
        logger.info(f"Saved result to {result_file}")

        # Save trajectory in Toolathlon format
        trajectory_file = output_dir / f"{task.task_id}_trajectory.json"
        save_trajectory(result.trajectory, str(trajectory_file))

        # Print summary
        print(f"\n{'='*60}")
        print(f"Task: {task.task_id}")
        print(f"Success: {result.success}")
        print(f"Steps: {len(result.trajectory.steps)}")
        if result.error:
            print(f"Error: {result.error}")
        if result.trace_violations:
            print(f"Trace violations: {len(result.trace_violations)}")
        print(f"{'='*60}")

        return 0 if result.success else 1

    finally:
        agent.disconnect()


if __name__ == "__main__":
    sys.exit(main())
