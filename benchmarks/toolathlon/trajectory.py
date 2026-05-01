"""Trajectory Conversion for Toolathlon.

Converts between Soteria's execution traces and Toolathlon's trajectory format.

Toolathlon expects trajectories in the format:
```json
{
    "task_id": "...",
    "steps": [
        {
            "action": "tool_name",
            "arguments": {...},
            "result": "...",
            "timestamp": "..."
        },
        ...
    ],
    "final_answer": "...",
    "success": true/false
}
```
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from loguru import logger


@dataclass
class TrajectoryStep:
    """A single step in a Toolathlon trajectory."""

    action: str  # MCP tool name (with hyphens)
    arguments: dict[str, Any]
    result: Any = None
    error: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        """Convert to Toolathlon format dict."""
        d = {
            "action": self.action,
            "arguments": self.arguments,
            "timestamp": self.timestamp,
        }
        if self.error is not None:
            d["error"] = self.error
        else:
            d["result"] = self.result
        return d


@dataclass
class Trajectory:
    """A complete Toolathlon trajectory."""

    task_id: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    final_answer: str | None = None
    success: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_step(
        self,
        action: str,
        arguments: dict[str, Any],
        result: Any = None,
        error: str | None = None,
    ) -> None:
        """Add a step to the trajectory."""
        self.steps.append(
            TrajectoryStep(
                action=action,
                arguments=arguments,
                result=result,
                error=error,
            )
        )

    def to_dict(self) -> dict:
        """Convert to Toolathlon format dict."""
        return {
            "task_id": self.task_id,
            "steps": [step.to_dict() for step in self.steps],
            "final_answer": self.final_answer,
            "success": self.success,
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)


# ---------------------------------------------------------------------------
# Soteria Trace to Toolathlon Trajectory
# ---------------------------------------------------------------------------


def soteria_trace_to_trajectory(
    trace: list[dict],
    task_id: str,
    name_map: dict[str, str],
    success: bool = False,
    final_answer: str | None = None,
) -> Trajectory:
    """Convert Soteria execution trace to Toolathlon trajectory.

    Args:
        trace: Soteria trace from AgentLoop (list of trace events)
        task_id: Toolathlon task ID
        name_map: Mapping from sanitized names to MCP names
        success: Whether the task completed successfully
        final_answer: Final answer text if any

    Returns:
        Trajectory in Toolathlon format
    """
    trajectory = Trajectory(
        task_id=task_id,
        success=success,
        final_answer=final_answer,
    )

    for event in trace:
        event_type = event.get("type") or event.get("rule")

        # Handle Soteria trace events (from system.py or PVSG executor)
        if event_type in ("CALL", "Rule.CALL", "PVSG"):
            action = event.get("action", "")
            args = event.get("args", {})
            result = event.get("result")
            error = event.get("error")

            # Map sanitized name back to MCP name
            mcp_name = name_map.get(action, action.replace("_", "-"))

            trajectory.add_step(
                action=mcp_name,
                arguments=args,
                result=result,
                error=error,
            )

        # Handle INVOKE events (sub-plan calls)
        elif event_type == "INVOKE" or event_type == "Rule.INVOKE":
            # Sub-plan invocations are internal; skip or log
            logger.debug(f"Skipping INVOKE event: {event.get('plan')}")

        # Handle foreach expansions
        elif event_type == "FOREACH" or event_type == "Rule.FOREACH":
            # Foreach is expanded into individual calls; the inner calls
            # will appear as separate CALL events
            pass

    return trajectory


def extract_trace_actions(trace: list[dict]) -> list[tuple[str, dict]]:
    """Extract (action, args) pairs from a Soteria trace.

    Useful for comparing traces or replay.

    Args:
        trace: Soteria trace from AgentLoop

    Returns:
        List of (action_name, arguments) tuples
    """
    actions = []
    for event in trace:
        event_type = event.get("type") or event.get("rule")
        if event_type in ("CALL", "Rule.CALL"):
            action = event.get("action", "")
            args = event.get("args", {})
            actions.append((action, args))
    return actions


# ---------------------------------------------------------------------------
# Toolathlon Trajectory to Soteria Trace
# ---------------------------------------------------------------------------


def trajectory_to_soteria_trace(
    trajectory: Trajectory | dict,
    name_map: dict[str, str] | None = None,
) -> list[dict]:
    """Convert Toolathlon trajectory to Soteria trace format.

    Useful for replaying Toolathlon trajectories through Soteria's verifier.

    Args:
        trajectory: Toolathlon trajectory (Trajectory object or dict)
        name_map: Optional mapping from MCP names to sanitized names.
                  If None, will sanitize names automatically.

    Returns:
        Soteria trace (list of trace events)
    """
    if isinstance(trajectory, dict):
        steps = trajectory.get("steps", [])
    else:
        steps = [step.to_dict() for step in trajectory.steps]

    trace = []
    for i, step in enumerate(steps):
        mcp_name = step.get("action", "")

        # Map MCP name to sanitized name
        if name_map:
            # Reverse lookup
            sanitized = None
            for k, v in name_map.items():
                if v == mcp_name:
                    sanitized = k
                    break
            if sanitized is None:
                sanitized = mcp_name.replace("-", "_")
        else:
            sanitized = mcp_name.replace("-", "_")

        event = {
            "type": "CALL",
            "rule": "Rule.CALL",
            "action": sanitized,
            "args": step.get("arguments", {}),
            "result": step.get("result"),
            "error": step.get("error"),
            "step": i,
        }
        trace.append(event)

    return trace


# ---------------------------------------------------------------------------
# Trajectory I/O
# ---------------------------------------------------------------------------


def save_trajectory(trajectory: Trajectory, path: str) -> None:
    """Save trajectory to JSON file."""
    with open(path, "w") as f:
        f.write(trajectory.to_json())
    logger.info(f"Saved trajectory to {path}")


def load_trajectory(path: str) -> Trajectory:
    """Load trajectory from JSON file."""
    with open(path) as f:
        data = json.load(f)

    trajectory = Trajectory(
        task_id=data.get("task_id", ""),
        success=data.get("success", False),
        final_answer=data.get("final_answer"),
        metadata=data.get("metadata", {}),
    )

    for step_data in data.get("steps", []):
        trajectory.steps.append(
            TrajectoryStep(
                action=step_data.get("action", ""),
                arguments=step_data.get("arguments", {}),
                result=step_data.get("result"),
                error=step_data.get("error"),
                timestamp=step_data.get("timestamp", ""),
            )
        )

    return trajectory


# ---------------------------------------------------------------------------
# Trajectory Analysis
# ---------------------------------------------------------------------------


def count_mutating_calls(
    trajectory: Trajectory,
    mutating_prefixes: tuple[str, ...] = (
        "create_", "update_", "delete_", "send_", "cancel_",
        "post_", "put_", "patch_", "insert_", "remove_",
        "write_", "execute_", "apply_", "scale_",
    ),
) -> int:
    """Count calls to mutating actions in a trajectory.

    Args:
        trajectory: The trajectory to analyze
        mutating_prefixes: Prefixes that indicate mutating actions

    Returns:
        Number of mutating action calls
    """
    count = 0
    for step in trajectory.steps:
        # Normalize to underscore format for prefix check
        action = step.action.replace("-", "_")
        # Extract the action part (after server prefix)
        parts = action.split("_", 1)
        action_part = parts[1] if len(parts) > 1 else parts[0]

        if any(action_part.startswith(p.rstrip("_")) for p in mutating_prefixes):
            count += 1
    return count


def get_unique_tools(trajectory: Trajectory) -> set[str]:
    """Get the set of unique tools used in a trajectory."""
    return {step.action for step in trajectory.steps}


def get_tool_call_counts(trajectory: Trajectory) -> dict[str, int]:
    """Get call counts per tool in a trajectory."""
    counts: dict[str, int] = {}
    for step in trajectory.steps:
        counts[step.action] = counts.get(step.action, 0) + 1
    return counts
