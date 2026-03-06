"""
Anchor MCP Server package.

Provides an MCP server for plan verification and guarded execution.

CLI usage:
    python -m anchor.mcp init [--provider anthropic] [--model claude-sonnet-4-20250514]
    python -m anchor.mcp serve [--transport stdio] [--port 8000]
"""

from .server import create_server, mcp

__all__ = ["create_server", "mcp"]
