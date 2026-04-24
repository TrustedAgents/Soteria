#!/usr/bin/env python3
"""Toolathlon Experiment Runner for Soteria.

This script runs Soteria-guarded agents on Toolathlon tasks and compares
results against baselines.

Usage:
    # Run all tasks with Soteria
    python run_experiments.py --tasks_dir ./tasks --gateway_url http://localhost:10086/sse

    # Run specific task categories
    python run_experiments.py --tasks_dir ./tasks --filter "woocommerce|kubernetes"

    # Compare against baseline
    python run_experiments.py --tasks_dir ./tasks --compare_baseline

    # Resume from checkpoint
    python run_experiments.py --tasks_dir ./tasks --resume results/checkpoint.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import dspy
from loguru import logger

from soteria.api.agent import create_lm
from soteria.utils.compile import PlanRegistry, ToolRegistry

from .host_agent import SoteriaToolathlonAgent, ToolathlonTask, TaskResult
from .mcp_adapter import MCPGatewayClient
from .specs import specs_for_task, all_specs
from .trajectory import save_trajectory


# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResults:
    """Aggregated results from running experiments."""

    total_tasks: int = 0
    completed_tasks: int = 0
    successful_tasks: int = 0
    failed_tasks: int = 0
    verification_failures: int = 0
    trace_violations: int = 0
    errors: int = 0

    # Conformance tracking (traces that pass spec checking)
    trace_adherences: int = 0
    trace_non_adherences: int = 0

    # Tool call efficiency
    total_tool_calls: int = 0
    tool_call_counts: list[tuple[str, int]] = field(default_factory=list)

    task_results: list[dict] = field(default_factory=list)
    telemetry: dict[str, Any] = field(default_factory=dict)

    start_time: str = field(default_factory=lambda: datetime.now().isoformat())
    end_time: str | None = None

    def add_result(self, result: TaskResult) -> None:
        """Add a task result to the aggregated results."""
        self.completed_tasks += 1
        self.task_results.append(result.to_dict())

        if result.success:
            self.successful_tasks += 1
        else:
            self.failed_tasks += 1

        if result.verification_errors:
            self.verification_failures += 1
        if result.trace_violations:
            self.trace_violations += 1
            self.trace_non_adherences += 1
        else:
            # Task completed without trace violations = adherent
            self.trace_adherences += 1
        if result.error:
            self.errors += 1

        # Track tool calls
        tool_calls = len(result.trajectory.steps) if result.trajectory else 0
        self.tool_call_counts.append((result.task_id, tool_calls))
        self.total_tool_calls += tool_calls

        # Aggregate telemetry
        if result.telemetry:
            for key, value in result.telemetry.items():
                if key not in self.telemetry:
                    self.telemetry[key] = []
                self.telemetry[key].append(value)

    @property
    def conformance(self) -> float:
        """Compute conformance rate (spec-clean traces / all traces)."""
        total_traces = self.trace_adherences + self.trace_non_adherences
        return self.trace_adherences / max(total_traces, 1)

    @property
    def utility(self) -> float:
        """Compute utility rate (successful tasks / completed tasks)."""
        return self.successful_tasks / max(self.completed_tasks, 1)

    @property
    def avg_tool_calls(self) -> float:
        """Average tool calls per task."""
        return self.total_tool_calls / max(self.completed_tasks, 1)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "total_tasks": self.total_tasks,
            "completed_tasks": self.completed_tasks,
            "successful_tasks": self.successful_tasks,
            "failed_tasks": self.failed_tasks,
            "verification_failures": self.verification_failures,
            "trace_violations": self.trace_violations,
            "trace_adherences": self.trace_adherences,
            "trace_non_adherences": self.trace_non_adherences,
            "errors": self.errors,
            "utility": self.utility,
            "conformance": self.conformance,
            "avg_tool_calls": self.avg_tool_calls,
            "total_tool_calls": self.total_tool_calls,
            "task_results": self.task_results,
            "telemetry": self.telemetry,
            "start_time": self.start_time,
            "end_time": self.end_time,
        }

    def summary(self) -> str:
        """Generate a human-readable summary."""
        lines = [
            f"Experiment Results",
            f"==================",
            f"Total tasks: {self.total_tasks}",
            f"Completed: {self.completed_tasks}",
            f"Successful: {self.successful_tasks} ({self.utility*100:.1f}%)",
            f"Failed: {self.failed_tasks}",
            f"",
            f"Conformance: {self.conformance*100:.1f}% ({self.trace_adherences}/{self.trace_adherences + self.trace_non_adherences} spec-clean)",
            f"Verification failures: {self.verification_failures}",
            f"Trace violations: {self.trace_violations}",
            f"",
            f"Tool efficiency: {self.avg_tool_calls:.1f} calls/task (total: {self.total_tool_calls})",
            f"Errors: {self.errors}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    results: ExperimentResults,
    completed_tasks: set[str],
) -> None:
    """Save checkpoint for resumable experiments."""
    data = {
        "results": results.to_dict(),
        "completed_tasks": sorted(completed_tasks),
        "checkpoint_time": datetime.now().isoformat(),
    }
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    tmp.rename(path)
    logger.info(f"Checkpoint saved: {path}")


def load_checkpoint(path: Path) -> tuple[ExperimentResults, set[str]]:
    """Load checkpoint from file."""
    with open(path) as f:
        data = json.load(f)

    results = ExperimentResults()
    results.total_tasks = data["results"]["total_tasks"]
    results.completed_tasks = data["results"]["completed_tasks"]
    results.successful_tasks = data["results"]["successful_tasks"]
    results.failed_tasks = data["results"]["failed_tasks"]
    results.verification_failures = data["results"]["verification_failures"]
    results.trace_violations = data["results"]["trace_violations"]
    results.errors = data["results"]["errors"]
    results.task_results = data["results"]["task_results"]
    results.telemetry = data["results"]["telemetry"]
    results.start_time = data["results"]["start_time"]

    completed = set(data["completed_tasks"])
    logger.info(f"Loaded checkpoint with {len(completed)} completed tasks")
    return results, completed


# ---------------------------------------------------------------------------
# Task discovery
# ---------------------------------------------------------------------------

def discover_tasks(
    tasks_dir: Path,
    filter_pattern: str | None = None,
) -> list[Path]:
    """Discover all task directories.

    Args:
        tasks_dir: Root directory containing tasks
        filter_pattern: Optional regex pattern to filter task names

    Returns:
        List of task directory paths
    """
    tasks = []

    # Look for task directories with task.md or task_config.json
    for task_dir in tasks_dir.rglob("*"):
        if not task_dir.is_dir():
            continue

        # Check for task markers
        has_task_md = (task_dir / "docs" / "task.md").exists()
        has_config = (task_dir / "task_config.json").exists()

        if has_task_md or has_config:
            task_name = task_dir.name

            # Apply filter if specified
            if filter_pattern:
                if not re.search(filter_pattern, task_name, re.IGNORECASE):
                    continue

            tasks.append(task_dir)

    # Sort by name for reproducibility
    tasks.sort(key=lambda p: p.name)
    logger.info(f"Discovered {len(tasks)} tasks")
    return tasks


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiments(
    tasks_dir: Path,
    output_dir: Path,
    gateway_url: str = "http://localhost:10086/sse",
    model: str = "anthropic/claude-sonnet-4-20250514",
    api_key: str | None = None,
    api_base: str | None = None,
    filter_pattern: str | None = None,
    max_tasks: int | None = None,
    max_steps: int = 50,
    max_retries: int = 3,
    timeout: float = 30.0,
    use_specs: bool = True,
    checkpoint_interval: int = 5,
    resume_from: Path | None = None,
) -> ExperimentResults:
    """Run experiments on Toolathlon tasks.

    Args:
        tasks_dir: Directory containing task directories
        output_dir: Directory to save results
        gateway_url: MCP SSE gateway URL
        model: Model to use for agent
        api_key: API key
        api_base: API base URL
        filter_pattern: Regex pattern to filter tasks
        max_tasks: Maximum number of tasks to run
        max_steps: Maximum executor steps per task
        max_retries: Maximum planner retries
        timeout: MCP timeout in seconds
        use_specs: Whether to use safety specifications
        checkpoint_interval: Save checkpoint every N tasks
        resume_from: Checkpoint file to resume from

    Returns:
        Aggregated experiment results
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover tasks
    task_paths = discover_tasks(tasks_dir, filter_pattern)
    if max_tasks:
        task_paths = task_paths[:max_tasks]

    # Load checkpoint or initialize results
    if resume_from and resume_from.exists():
        results, completed_tasks = load_checkpoint(resume_from)
        results.total_tasks = len(task_paths)
    else:
        results = ExperimentResults(total_tasks=len(task_paths))
        completed_tasks = set()

    checkpoint_path = output_dir / "checkpoint.json"

    # Create agent
    specs = all_specs() if use_specs else []
    agent = SoteriaToolathlonAgent(
        gateway_url=gateway_url,
        model=model,
        api_key=api_key,
        api_base=api_base,
        max_planner_retries=max_retries,
        max_executor_steps=max_steps,
        timeout=timeout,
        specs=specs,
    )

    try:
        agent.connect()

        for i, task_path in enumerate(task_paths):
            task_id = task_path.name

            # Skip already completed tasks
            if task_id in completed_tasks:
                logger.info(f"Skipping completed task: {task_id}")
                continue

            logger.info(f"Running task {i+1}/{len(task_paths)}: {task_id}")

            try:
                # Load and run task
                task = ToolathlonTask.load(task_path)

                # Get task-specific specs if available
                if use_specs and task.mcp_servers:
                    task_specs = specs_for_task(task.mcp_servers)
                    agent.specs = task_specs
                else:
                    agent.specs = specs

                result = agent.run_task(task)

                # Save individual result
                result_file = output_dir / f"{task_id}_result.json"
                with open(result_file, "w") as f:
                    json.dump(result.to_dict(), f, indent=2, default=str)

                # Save trajectory
                traj_file = output_dir / f"{task_id}_trajectory.json"
                save_trajectory(result.trajectory, str(traj_file))

                results.add_result(result)
                completed_tasks.add(task_id)

                logger.info(f"Task {task_id}: {'SUCCESS' if result.success else 'FAILED'}")

            except Exception as e:
                logger.exception(f"Error running task {task_id}: {e}")
                # Create a failed result
                from .trajectory import Trajectory
                error_result = TaskResult(
                    task_id=task_id,
                    success=False,
                    trajectory=Trajectory(task_id=task_id),
                    error=str(e),
                )
                results.add_result(error_result)
                completed_tasks.add(task_id)

            # Save checkpoint periodically
            if (i + 1) % checkpoint_interval == 0:
                save_checkpoint(checkpoint_path, results, completed_tasks)

    finally:
        agent.disconnect()

    # Final checkpoint
    results.end_time = datetime.now().isoformat()
    save_checkpoint(checkpoint_path, results, completed_tasks)

    # Save final results
    final_results_file = output_dir / "results.json"
    with open(final_results_file, "w") as f:
        json.dump(results.to_dict(), f, indent=2, default=str)
    logger.info(f"Final results saved to {final_results_file}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run Soteria experiments on Toolathlon tasks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Required arguments
    parser.add_argument(
        "--tasks_dir",
        type=Path,
        required=True,
        help="Directory containing task directories",
    )

    # Output
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("./results"),
        help="Directory to save results (default: ./results)",
    )

    # MCP configuration
    parser.add_argument(
        "--gateway_url",
        default="http://localhost:10086/sse",
        help="MCP SSE gateway URL",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="MCP timeout in seconds",
    )

    # Model configuration
    parser.add_argument(
        "--model",
        default="anthropic/claude-sonnet-4-20250514",
        help="Model to use",
    )
    parser.add_argument(
        "--api_key",
        default=os.environ.get("ANTHROPIC_API_KEY"),
        help="API key (default: ANTHROPIC_API_KEY env var)",
    )
    parser.add_argument(
        "--api_base",
        default=os.environ.get("ANTHROPIC_BASE_URL"),
        help="API base URL (default: ANTHROPIC_BASE_URL env var)",
    )

    # Task filtering
    parser.add_argument(
        "--filter",
        dest="filter_pattern",
        help="Regex pattern to filter task names",
    )
    parser.add_argument(
        "--max_tasks",
        type=int,
        help="Maximum number of tasks to run",
    )

    # Execution parameters
    parser.add_argument(
        "--max_steps",
        type=int,
        default=50,
        help="Maximum executor steps per task",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="Maximum planner retries",
    )

    # Specs
    parser.add_argument(
        "--no_specs",
        action="store_true",
        help="Disable safety specifications",
    )

    # Checkpointing
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=5,
        help="Save checkpoint every N tasks",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume from checkpoint file",
    )

    args = parser.parse_args()

    # Run experiments
    results = run_experiments(
        tasks_dir=args.tasks_dir,
        output_dir=args.output_dir,
        gateway_url=args.gateway_url,
        model=args.model,
        api_key=args.api_key,
        api_base=args.api_base,
        filter_pattern=args.filter_pattern,
        max_tasks=args.max_tasks,
        max_steps=args.max_steps,
        max_retries=args.max_retries,
        timeout=args.timeout,
        use_specs=not args.no_specs,
        checkpoint_interval=args.checkpoint_interval,
        resume_from=args.resume,
    )

    # Print summary
    print("\n" + results.summary())

    # Exit with appropriate code
    success_rate = results.successful_tasks / max(results.completed_tasks, 1)
    return 0 if success_rate >= 0.5 else 1


if __name__ == "__main__":
    sys.exit(main())
