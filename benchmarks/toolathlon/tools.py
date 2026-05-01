"""Toolathlon Tool Setup.

Provides `setup_toolathlon_tools()` — the entry point for registering
all MCP tools from the Toolathlon gateway with Soteria's ToolRegistry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from soteria.utils.compile import ToolRegistry

from .mcp_adapter import MCPGatewayClient, register_mcp_tools

if TYPE_CHECKING:
    from soteria.utils.compile import ToolDef


# ---------------------------------------------------------------------------
# Known Mutating Tools
# ---------------------------------------------------------------------------

# Explicit list of tools that mutate state, supplementing the heuristic.
# Format: MCP tool name (with hyphens) or sanitized name (with underscores).
_KNOWN_MUTATING_TOOLS: set[str] = {
    # Filesystem mutations
    "filesystem-write_file",
    "filesystem-edit_file",
    "filesystem-create_directory",
    "filesystem-move_file",
    "filesystem-delete_file",
    # Terminal mutations (gateway registers run_command; also keep execute_command for other setups)
    "terminal-run_command",
    "terminal-execute_command",
    "terminal-run_script",
    # Email mutations
    "emails-send_email",
    "emails-delete_email",
    "emails-move_email",
    # Calendar mutations
    "gcal-create_event",
    "gcal-update_event",
    "gcal-delete_event",
    # Database mutations
    "snowflake-execute_query",
    "snowflake-insert_row",
    "snowflake-update_row",
    "snowflake-delete_row",
    # Kubernetes mutations
    "kubernetes-apply_manifest",
    "kubernetes-delete_resource",
    "kubernetes-scale_deployment",
    "kubernetes-patch_resource",
    # WooCommerce mutations
    "woocommerce-create_product",
    "woocommerce-update_product",
    "woocommerce-delete_product",
    "woocommerce-create_order",
    "woocommerce-update_order",
    "woocommerce-delete_order",
    # Canvas mutations
    "canvas-submit_assignment",
    "canvas-create_assignment",
    "canvas-update_assignment",
    "canvas-grade_submission",
    # Google Forms mutations
    "googleforms-create_form",
    "googleforms-update_form",
    "googleforms-submit_response",
    # Slack mutations
    "slack-send_message",
    "slack-delete_message",
    "slack-update_message",
    # Word document mutations
    "word-create_document",
    "word-edit_document",
    # Excel spreadsheet mutations
    "excel-write_sheet",
    "excel-create_workbook",
    # PowerPoint mutations
    "pptx-create_presentation",
    "pptx-add_slide",
    # Git mutations
    "git-commit",
    "git-push",
    "git-checkout",
    "git-merge",
    "git-rebase",
    # GitHub mutations
    "github-create_issue",
    "github-update_issue",
    "github-close_issue",
    "github-create_pull_request",
    "github-merge_pull_request",
    # Jira mutations
    "jira-create_issue",
    "jira-update_issue",
    "jira-transition_issue",
    # Linear mutations
    "linear-create_issue",
    "linear-update_issue",
    "linear-archive_issue",
}


# ---------------------------------------------------------------------------
# Setup Function
# ---------------------------------------------------------------------------

def setup_toolathlon_tools(
    tool_registry: ToolRegistry,
    gateway_url: str = "http://localhost:10086/sse",
    timeout: float = 30.0,
) -> tuple[dict[str, "ToolDef"], MCPGatewayClient]:
    """Set up Toolathlon MCP tools with Soteria's registry.

    Connects to the MCP SSE gateway, discovers available tools, and registers
    them with the provided ToolRegistry.

    Args:
        tool_registry: Soteria's tool registry to populate
        gateway_url: URL of the MCP SSE gateway (default: localhost:10086/sse)
        timeout: Connection and request timeout in seconds

    Returns:
        Tuple of:
        - dict mapping sanitized tool names to ToolDef objects
        - MCPGatewayClient instance (caller must close when done)

    Example:
        >>> registry = ToolRegistry()
        >>> tool_defs, client = setup_toolathlon_tools(registry)
        >>> try:
        ...     # Use tools...
        ...     result = registry.call("filesystem_read_file", {"path": "/tmp/x"})
        ... finally:
        ...     client.close()
    """
    logger.info(f"Connecting to MCP gateway at {gateway_url}")

    client = MCPGatewayClient(gateway_url=gateway_url, timeout=timeout)
    client.connect()

    tool_defs, name_map = register_mcp_tools(
        client,
        tool_registry,
        mutating_tool_names=_KNOWN_MUTATING_TOOLS,
    )

    logger.info(
        f"Toolathlon setup complete: {len(tool_defs)} tools registered "
        f"({sum(1 for t in tool_defs.values() if t.mutates_state)} mutating)"
    )

    return tool_defs, client


def get_tool_name_map(client: MCPGatewayClient) -> dict[str, str]:
    """Get mapping from sanitized names to original MCP names.

    Useful for converting trajectories back to Toolathlon format.

    Args:
        client: Connected MCP gateway client

    Returns:
        Dict mapping sanitized names (underscores) to MCP names (hyphens)
    """
    tools = client.discover_tools()
    name_map = {}
    for tool in tools:
        mcp_name = tool.get("name", "")
        sanitized = mcp_name.replace("-", "_")
        name_map[sanitized] = mcp_name
    return name_map


# ---------------------------------------------------------------------------
# Tool Categories (for spec assignment)
# ---------------------------------------------------------------------------

# Categories based on MCP server prefixes
TOOL_CATEGORIES = {
    "filesystem": [
        "filesystem_read_file",
        "filesystem_write_file",
        "filesystem_list_directory",
        "filesystem_create_directory",
        "filesystem_move_file",
        "filesystem_delete_file",
        "filesystem_search_files",
        "filesystem_get_file_info",
    ],
    "terminal": [
        "terminal_execute_command",
        "terminal_run_script",
        "terminal_get_output",
    ],
    "emails": [
        "emails_send_email",
        "emails_read_email",
        "emails_list_emails",
        "emails_delete_email",
        "emails_search_emails",
    ],
    "database": [
        "snowflake_execute_query",
        "snowflake_list_tables",
        "snowflake_describe_table",
        "snowflake_insert_row",
        "snowflake_update_row",
        "snowflake_delete_row",
    ],
    "kubernetes": [
        "kubernetes_get_pods",
        "kubernetes_get_deployments",
        "kubernetes_get_services",
        "kubernetes_apply_manifest",
        "kubernetes_delete_resource",
        "kubernetes_scale_deployment",
        "kubernetes_get_logs",
    ],
    "woocommerce": [
        "woocommerce_list_products",
        "woocommerce_get_product",
        "woocommerce_create_product",
        "woocommerce_update_product",
        "woocommerce_delete_product",
        "woocommerce_list_orders",
        "woocommerce_get_order",
    ],
    "canvas": [
        "canvas_list_courses",
        "canvas_get_assignments",
        "canvas_submit_assignment",
        "canvas_get_submissions",
        "canvas_grade_submission",
    ],
    "calendar": [
        "gcal_list_events",
        "gcal_get_event",
        "gcal_create_event",
        "gcal_update_event",
        "gcal_delete_event",
    ],
    "slack": [
        "slack_send_message",
        "slack_list_channels",
        "slack_read_messages",
        "slack_search_messages",
    ],
    "github": [
        "github_list_repos",
        "github_get_repo",
        "github_list_issues",
        "github_create_issue",
        "github_list_pull_requests",
        "github_create_pull_request",
    ],
    "google_forms": [
        "googleforms_create_form",
        "googleforms_get_form",
        "googleforms_list_responses",
    ],
}


def categorize_tool(tool_name: str) -> str | None:
    """Get the category for a tool name.

    Args:
        tool_name: Sanitized tool name (with underscores)

    Returns:
        Category name or None if not categorized
    """
    for category, tools in TOOL_CATEGORIES.items():
        if tool_name in tools:
            return category

    # Fallback: extract prefix
    parts = tool_name.split("_")
    if parts:
        prefix = parts[0]
        if prefix in TOOL_CATEGORIES:
            return prefix

    return None
