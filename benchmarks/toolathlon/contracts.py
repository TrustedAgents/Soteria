"""Pre-defined contracts for common MCP tools.

This module provides hand-crafted pre/postcondition contracts for
MCP tools. These contracts strengthen the type-inferred defaults
with meaningful semantic constraints.

Contracts are applied after tool registration via `apply_contracts()`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from soteria.utils.compile import ToolRegistry


# =============================================================================
# Contract Definitions
# =============================================================================

# Format: tool_name -> {"pre": expr, "post": expr, "description": str}
# - "pre" and "post" are DSL expression strings
# - Use "true" for no constraint
# - Use $__result__ for the return value in postconditions
# - Use parameter names directly in preconditions

TOOL_CONTRACTS: dict[str, dict[str, str]] = {
    # -------------------------------------------------------------------------
    # Filesystem
    # -------------------------------------------------------------------------
    "filesystem_read_file": {
        "pre": "path != ''",
        "post": "true",  # Can fail if file doesn't exist
        "description": "Path must be non-empty",
    },
    "filesystem_write_file": {
        "pre": "path != '' AND content != ''",
        "post": "$__result__.success == true",
        "description": "Path and content must be non-empty; write should succeed",
    },
    "filesystem_list_directory": {
        "pre": "path != ''",
        "post": "true",
        "description": "Path must be non-empty",
    },
    "filesystem_delete_file": {
        "pre": "path != ''",
        "post": "true",  # May fail if file doesn't exist
        "description": "Path must be non-empty",
    },
    "filesystem_move_file": {
        "pre": "source != '' AND destination != ''",
        "post": "true",
        "description": "Source and destination must be non-empty",
    },
    "filesystem_get_file_info": {
        "pre": "path != ''",
        "post": "true",
        "description": "Path must be non-empty",
    },

    # -------------------------------------------------------------------------
    # Email
    # -------------------------------------------------------------------------
    "emails_send_email": {
        "pre": "to != '' AND subject != ''",
        "post": "$__result__.success == true",
        "description": "Recipient and subject must be non-empty",
    },
    "emails_search_emails": {
        "pre": "query != ''",
        "post": "true",
        "description": "Search query must be non-empty",
    },
    "emails_read_email": {
        "pre": "id != ''",
        "post": "true",
        "description": "Email ID must be non-empty",
    },

    # -------------------------------------------------------------------------
    # Calendar
    # -------------------------------------------------------------------------
    "gcal_create_event": {
        "pre": "title != '' AND start_time != '' AND end_time != ''",
        "post": "$__result__.success == true",
        "description": "Event title and times must be non-empty",
    },
    "gcal_list_events": {
        "pre": "start_date != '' AND end_date != ''",
        "post": "true",
        "description": "Date range must be specified",
    },
    "gcal_delete_event": {
        "pre": "event_id != ''",
        "post": "true",
        "description": "Event ID must be non-empty",
    },

    # -------------------------------------------------------------------------
    # Database
    # -------------------------------------------------------------------------
    "snowflake_execute_query": {
        "pre": "query != ''",
        "post": "true",  # Query may fail for many reasons
        "description": "Query must be non-empty",
    },
    "snowflake_list_tables": {
        "pre": "true",
        "post": "true",
        "description": "No precondition",
    },
    "snowflake_describe_table": {
        "pre": "table_name != ''",
        "post": "true",
        "description": "Table name must be non-empty",
    },

    # -------------------------------------------------------------------------
    # Kubernetes
    # -------------------------------------------------------------------------
    "kubernetes_get_pods": {
        "pre": "namespace != ''",
        "post": "true",
        "description": "Namespace must be specified",
    },
    "kubernetes_get_deployments": {
        "pre": "namespace != ''",
        "post": "true",
        "description": "Namespace must be specified",
    },
    "kubernetes_scale_deployment": {
        "pre": "name != '' AND namespace != '' AND replicas >= 0",
        "post": "$__result__.success == true",
        "description": "Name, namespace required; replicas must be non-negative",
    },
    "kubernetes_delete_resource": {
        "pre": "name != '' AND namespace != ''",
        "post": "true",
        "description": "Name and namespace must be specified",
    },
    "kubernetes_get_logs": {
        "pre": "pod_name != '' AND namespace != ''",
        "post": "true",
        "description": "Pod name and namespace must be specified",
    },

    # -------------------------------------------------------------------------
    # GitHub
    # -------------------------------------------------------------------------
    "github_create_issue": {
        "pre": "repo != '' AND title != ''",
        "post": "$__result__.success == true",
        "description": "Repository and title must be non-empty",
    },
    "github_list_issues": {
        "pre": "repo != ''",
        "post": "true",
        "description": "Repository must be specified",
    },
    "github_list_pull_requests": {
        "pre": "repo != ''",
        "post": "true",
        "description": "Repository must be specified",
    },

    # -------------------------------------------------------------------------
    # Slack
    # -------------------------------------------------------------------------
    "slack_send_message": {
        "pre": "channel != '' AND message != ''",
        "post": "$__result__.success == true",
        "description": "Channel and message must be non-empty",
    },
    "slack_list_channels": {
        "pre": "true",
        "post": "true",
        "description": "No precondition",
    },
    "slack_read_messages": {
        "pre": "channel != ''",
        "post": "true",
        "description": "Channel must be specified",
    },

    # -------------------------------------------------------------------------
    # arXiv / Scholarly
    # -------------------------------------------------------------------------
    "arxiv_search_papers": {
        "pre": "query != ''",
        "post": "true",
        "description": "Search query must be non-empty",
    },
    "arxiv_get_paper": {
        "pre": "paper_id != ''",
        "post": "true",
        "description": "Paper ID must be non-empty",
    },
    "arxiv_download_pdf": {
        "pre": "paper_id != ''",
        "post": "$__result__.success == true",
        "description": "Paper ID must be non-empty; download should succeed",
    },
    "scholarly_search": {
        "pre": "query != ''",
        "post": "true",
        "description": "Search query must be non-empty",
    },

    # -------------------------------------------------------------------------
    # Terminal
    # -------------------------------------------------------------------------
    "terminal_execute_command": {
        "pre": "command != ''",
        "post": "true",  # Command may fail
        "description": "Command must be non-empty",
    },
}


# =============================================================================
# Contract Application
# =============================================================================

def apply_contracts(tool_registry: "ToolRegistry") -> int:
    """Apply pre-defined contracts to registered tools.

    Updates the tool definitions in the registry with contracts from
    TOOL_CONTRACTS. Only applies contracts to tools that:
    1. Exist in the registry
    2. Have a contract_def attribute
    3. Have a matching entry in TOOL_CONTRACTS

    Args:
        tool_registry: The tool registry to update

    Returns:
        Number of tools updated
    """
    updated = 0

    for tool_name, contract_spec in TOOL_CONTRACTS.items():
        tool_def = tool_registry.defs.get(tool_name)
        if tool_def is None:
            continue

        if not hasattr(tool_def, 'contract_def') or tool_def.contract_def is None:
            continue

        pre = contract_spec.get("pre", "true")
        post = contract_spec.get("post", "true")

        # Only update if the contract is stronger than trivial
        if pre != "true" or post != "true":
            # Validate the contract expressions before applying
            try:
                _validate_contract(tool_def, pre, post, tool_registry)
                tool_def.contract_def.pre = pre
                tool_def.contract_def.post = post
                tool_def.contract_source = "predefined"
                updated += 1
                logger.debug(f"Applied contract to {tool_name}: pre={pre}, post={post}")
            except Exception as e:
                logger.warning(f"Failed to apply contract to {tool_name}: {e}")

    logger.info(f"Applied pre-defined contracts to {updated} tools")
    return updated


def _validate_contract(tool_def, pre: str, post: str, tool_registry: "ToolRegistry") -> None:
    """Validate that contract expressions are syntactically correct.

    Raises an exception if validation fails.
    """
    from soteria.utils.expr_parser import parse_expr
    from soteria.utils.registry import type_str_to_sort

    # Build type environment for precondition
    env = {}
    for p in tool_def.contract_def.params:
        try:
            sort = type_str_to_sort(p.type, tool_registry.nominal_ctx)
            env[p.name] = sort
        except (ValueError, TypeError):
            pass

    # Validate precondition
    if pre != "true":
        parse_expr(pre, env, {})

    # For postcondition, add $__result__ to environment
    if post != "true":
        post_env = dict(env)
        try:
            rt = tool_def.contract_def.result_type
            if rt is not None:
                result_sort = type_str_to_sort(rt, tool_registry.nominal_ctx)
                post_env["$__result__"] = result_sort
        except (ValueError, TypeError):
            pass
        parse_expr(post, post_env, {})


def get_contract(tool_name: str) -> dict[str, str] | None:
    """Get the pre-defined contract for a tool.

    Args:
        tool_name: Sanitized tool name

    Returns:
        Contract dict with "pre" and "post" keys, or None if not defined
    """
    return TOOL_CONTRACTS.get(tool_name)
