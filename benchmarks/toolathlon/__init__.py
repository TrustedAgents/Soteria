"""Soteria benchmarks for Toolathlon.

This package provides the integration layer between Soteria's plan-guided
verification system and the Toolathlon benchmark suite.

Key components:
- mcp_adapter: MCP SSE client for tool discovery and invocation
- tools: Tool registration with Soteria's registry
- trajectory: Trajectory conversion between formats
- host_agent: Soteria agent loop for Toolathlon tasks
- specs: Domain-specific safety specifications
- run_experiments: Batch experiment runner
- no_guardrail_baseline: Baseline agent for comparison
- compare_results: Results comparison utilities
"""

from .mcp_adapter import MCPGatewayClient, register_mcp_tools
from .tools import setup_toolathlon_tools, get_tool_name_map, TOOL_CATEGORIES
from .trajectory import (
    Trajectory,
    TrajectoryStep,
    soteria_trace_to_trajectory,
    trajectory_to_soteria_trace,
    save_trajectory,
    load_trajectory,
)
from .host_agent import SoteriaToolathlonAgent, ToolathlonTask, TaskResult

__all__ = [
    # MCP adapter
    "MCPGatewayClient",
    "register_mcp_tools",
    # Tools
    "setup_toolathlon_tools",
    "get_tool_name_map",
    "TOOL_CATEGORIES",
    # Trajectory
    "Trajectory",
    "TrajectoryStep",
    "soteria_trace_to_trajectory",
    "trajectory_to_soteria_trace",
    "save_trajectory",
    "load_trajectory",
    # Host agent
    "SoteriaToolathlonAgent",
    "ToolathlonTask",
    "TaskResult",
]
