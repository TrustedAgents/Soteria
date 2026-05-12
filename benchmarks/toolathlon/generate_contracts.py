#!/usr/bin/env python3
"""Generate improved tool contracts for Toolathlon MCP tools.

This script connects to a Toolathlon MCP gateway, discovers tools, and uses
LLM-assisted contract suggestion to generate meaningful pre/postconditions.

Usage:
    # With running MCP gateway
    python generate_contracts.py --gateway_url http://localhost:10086/sse

    # With mock server (for testing)
    python generate_contracts.py --mock

    # Save to file
    python generate_contracts.py --mock --output contracts.json
"""

import argparse
import json
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from loguru import logger

from soteria.utils.compile import ToolRegistry
from soteria.utils.contract_suggester import suggest_contracts, apply_suggestions
from soteria.api import configure_lm


def setup_mock_tools(registry: ToolRegistry) -> dict:
    """Register mock tools for testing contract generation."""
    from soteria.utils.compile import tool_def_from_callable

    # Define representative tool signatures
    mock_tools = {
        "filesystem_read_file": {
            "params": {"path": str},
            "result": str,
            "desc": "Read the contents of a file at the specified path",
            "mutates": False,
        },
        "filesystem_write_file": {
            "params": {"path": str, "content": str},
            "result": str,
            "desc": "Write content to a file at the specified path",
            "mutates": True,
        },
        "filesystem_list_directory": {
            "params": {"path": str},
            "result": str,  # JSON list
            "desc": "List contents of a directory",
            "mutates": False,
        },
        "terminal_execute_command": {
            "params": {"command": str, "cwd": str},
            "result": str,
            "desc": "Execute a shell command and return its output",
            "mutates": True,
        },
        "emails_send_email": {
            "params": {"to": str, "subject": str, "body": str},
            "result": str,
            "desc": "Send an email to the specified recipient",
            "mutates": True,
        },
        "emails_search_emails": {
            "params": {"query": str, "max_results": int},
            "result": str,  # JSON list
            "desc": "Search emails matching the query",
            "mutates": False,
        },
        "gcal_create_event": {
            "params": {"title": str, "start_time": str, "end_time": str, "description": str},
            "result": str,
            "desc": "Create a calendar event",
            "mutates": True,
        },
        "gcal_list_events": {
            "params": {"start_date": str, "end_date": str},
            "result": str,  # JSON list
            "desc": "List calendar events in the specified date range",
            "mutates": False,
        },
        "slack_send_message": {
            "params": {"channel": str, "message": str},
            "result": str,
            "desc": "Send a message to a Slack channel",
            "mutates": True,
        },
        "github_create_issue": {
            "params": {"repo": str, "title": str, "body": str},
            "result": str,
            "desc": "Create a new GitHub issue",
            "mutates": True,
        },
        "github_list_issues": {
            "params": {"repo": str, "state": str},
            "result": str,  # JSON list
            "desc": "List issues for a repository",
            "mutates": False,
        },
        "arxiv_search_papers": {
            "params": {"query": str, "max_results": int},
            "result": str,  # JSON list of papers
            "desc": "Search arXiv for academic papers matching the query",
            "mutates": False,
        },
        "arxiv_download_pdf": {
            "params": {"paper_id": str, "filename": str},
            "result": str,
            "desc": "Download a PDF paper from arXiv",
            "mutates": True,  # Creates file
        },
        "snowflake_execute_query": {
            "params": {"query": str},
            "result": str,  # JSON result set
            "desc": "Execute a SQL query against Snowflake",
            "mutates": True,  # Could be SELECT or INSERT/UPDATE
        },
        "kubernetes_get_pods": {
            "params": {"namespace": str},
            "result": str,  # JSON list
            "desc": "Get all pods in a Kubernetes namespace",
            "mutates": False,
        },
        "kubernetes_scale_deployment": {
            "params": {"name": str, "namespace": str, "replicas": int},
            "result": str,
            "desc": "Scale a Kubernetes deployment to the specified number of replicas",
            "mutates": True,
        },
    }

    tool_defs = {}
    for name, spec in mock_tools.items():
        def make_wrapper(tool_name, tool_desc):
            def wrapper(*args, **kwargs):
                return f"Mock result from {tool_name}"
            wrapper.__name__ = tool_name
            wrapper.__doc__ = tool_desc
            return wrapper

        wrapper = make_wrapper(name, spec["desc"])
        tool_def = tool_def_from_callable(
            wrapper,
            registry,
            name=name,
            param_types=spec["params"],
            result_type=spec["result"],
            mutates_state=spec["mutates"],
        )
        tool_defs[name] = tool_def

    return tool_defs


def setup_mcp_tools(registry: ToolRegistry, gateway_url: str) -> dict:
    """Register tools from MCP gateway."""
    from benchmarks.toolathlon.mcp_adapter import MCPGatewayClient, register_mcp_tools
    from benchmarks.toolathlon.tools import _KNOWN_MUTATING_TOOLS

    client = MCPGatewayClient(gateway_url=gateway_url, timeout=30.0)
    client.connect()

    tool_defs, _ = register_mcp_tools(
        client,
        registry,
        mutating_tool_names=_KNOWN_MUTATING_TOOLS,
    )

    return tool_defs


def format_contracts_for_output(suggestions: list[dict]) -> dict:
    """Format contract suggestions as a reusable JSON structure."""
    contracts = {}
    for s in suggestions:
        if s["pre"] is None and s["post"] is None:
            continue
        contracts[s["tool"]] = {
            "pre": s.get("pre", "true"),
            "post": s.get("post", "true"),
            "reasoning": s.get("reasoning", ""),
            "source": "llm-suggested",
        }
    return contracts


def main():
    parser = argparse.ArgumentParser(description="Generate tool contracts for Toolathlon")
    parser.add_argument("--gateway_url", type=str, default="http://localhost:10086/sse",
                        help="MCP gateway URL")
    parser.add_argument("--mock", action="store_true",
                        help="Use mock tools instead of MCP gateway")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file for contracts (JSON)")
    parser.add_argument("--model", type=str, default="anthropic/claude-sonnet-4-20250514",
                        help="LLM model for contract suggestion")
    parser.add_argument("--tools", type=str, nargs="*", default=None,
                        help="Specific tools to generate contracts for")
    parser.add_argument("--auto_apply", action="store_true",
                        help="Auto-apply suggestions to registry")
    args = parser.parse_args()

    # Configure LLM
    logger.info(f"Using model: {args.model}")
    configure_lm(args.model)

    # Set up tools
    registry = ToolRegistry()

    if args.mock:
        logger.info("Using mock tools for contract generation")
        tool_defs = setup_mock_tools(registry)
    else:
        logger.info(f"Connecting to MCP gateway: {args.gateway_url}")
        tool_defs = setup_mcp_tools(registry, args.gateway_url)

    logger.info(f"Registered {len(tool_defs)} tools")

    # Generate contracts
    suggestions = suggest_contracts(
        registry,
        tools=args.tools,
        include_type_inferred=True,
        auto_apply=args.auto_apply,
    )

    # Format and display results
    print("\n" + "=" * 60)
    print("GENERATED CONTRACTS")
    print("=" * 60)

    useful_count = 0
    for s in suggestions:
        pre_useful = s.get("pre") and s.get("pre") != "true"
        post_useful = s.get("post") and s.get("post") != "true"

        if pre_useful or post_useful:
            useful_count += 1
            print(f"\n{s['tool']}:")
            if pre_useful:
                print(f"  pre:  {s['pre']}")
            if post_useful:
                print(f"  post: {s['post']}")
            print(f"  why:  {s.get('reasoning', '')[:100]}...")

    print("\n" + "=" * 60)
    print(f"Generated {useful_count} useful contracts out of {len(suggestions)} tools")
    print("=" * 60)

    # Save to file if requested
    if args.output:
        contracts = format_contracts_for_output(suggestions)
        output_path = Path(args.output)
        with open(output_path, "w") as f:
            json.dump(contracts, f, indent=2)
        logger.info(f"Saved contracts to {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
