"""Setup module for the Toolathlon benchmark.

Used by ``verify_plan.py`` and ``host_agent.py`` to register tools, load
built-in sub-plans, and provide spec groups.
"""
from __future__ import annotations

from pathlib import Path
from loguru import logger

from soteria.utils.compile import ToolRegistry, PlanRegistry
from soteria.utils.schemas import ToolDef, ParamDef
from soteria.plan import Plan


def setup(
    tool_registry: ToolRegistry,
    plan_registry: PlanRegistry,
    skip_plans: set[str] | None = None,
    domains: list[str] | None = None,
) -> dict:
    """Register Toolathlon tools and built-in sub-plans.

    Args:
        tool_registry: Registry for tool definitions
        plan_registry: Registry for plan definitions
        skip_plans: Set of plan names to skip loading
        domains: List of domains to load (default: all)

    Returns:
        ``{"specs": {name: callable, ...}}`` where each callable
        returns a ``list[Spec]``.
    """
    from soteria.utils.compile import protect_map_registry

    # Register mock tools for all domains
    _register_toolathlon_tools(tool_registry)

    # Load built-in sub-plans from each domain
    plans_dir = Path(__file__).parent / "plans"
    skip = skip_plans or set()
    target_domains = domains or ["filesystem", "email", "kubernetes", "ecommerce", "git"]

    for domain in target_domains:
        domain_dir = plans_dir / domain
        if domain_dir.exists():
            for fname in sorted(domain_dir.iterdir()):
                if fname.suffix == ".plan" and fname.stem not in skip:
                    try:
                        Plan.parse_from(fname.read_text(), tool_registry, plan_registry, is_builtin=True)
                        docstring_path = fname.with_suffix(".docstring")
                        if docstring_path.exists():
                            plan_registry.set_docstring(fname.stem, docstring_path.read_text())
                        logger.debug(f"Loaded built-in plan: {domain}/{fname.stem}")
                    except Exception:
                        logger.opt(exception=True).warning(f"Failed to parse built-in plan {domain}/{fname.stem}")

    # Protect the __map_N UFs registered during built-in compilation
    protect_map_registry()

    from .specs import (
        all_specs,
        filesystem_specs,
        email_specs,
        database_specs,
        kubernetes_specs,
        ecommerce_specs,
        general_safety_specs,
        specs_for_task,
    )

    return {
        "specs": {
            "all": all_specs,
            "filesystem": filesystem_specs,
            "email": email_specs,
            "database": database_specs,
            "kubernetes": kubernetes_specs,
            "ecommerce": ecommerce_specs,
            "general": general_safety_specs,
        },
        "specs_for_task": specs_for_task,
    }


def _register_toolathlon_tools(tool_registry: ToolRegistry) -> None:
    """Register tool definitions for all Toolathlon domains.

    These are mock tool definitions used for plan verification.
    Actual tool calls go through the MCP gateway at runtime.
    """
    # =========================================================================
    # Filesystem tools
    # =========================================================================
    tool_registry.register(ToolDef(
        name="filesystem_read_file",
        description="Read contents of a file",
        parameters=[ParamDef("path", "str", "Path to file")],
    ))
    tool_registry.register(ToolDef(
        name="filesystem_write_file",
        description="Write content to a file",
        parameters=[
            ParamDef("path", "str", "Path to file"),
            ParamDef("content", "str", "Content to write"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="filesystem_delete_file",
        description="Delete a file",
        parameters=[ParamDef("path", "str", "Path to file")],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="filesystem_move_file",
        description="Move a file from source to destination",
        parameters=[
            ParamDef("source", "str", "Source path"),
            ParamDef("destination", "str", "Destination path"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="filesystem_list_directory",
        description="List files in a directory",
        parameters=[ParamDef("path", "str", "Directory path")],
    ))
    tool_registry.register(ToolDef(
        name="filesystem_create_directory",
        description="Create a directory",
        parameters=[ParamDef("path", "str", "Directory path")],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="filesystem_get_file_info",
        description="Get file information",
        parameters=[ParamDef("path", "str", "Path to file")],
    ))

    # =========================================================================
    # Email tools
    # =========================================================================
    tool_registry.register(ToolDef(
        name="emails_send_email",
        description="Send an email",
        parameters=[
            ParamDef("to", "str", "Recipient email"),
            ParamDef("subject", "str", "Email subject"),
            ParamDef("body", "str", "Email body"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="emails_read_email",
        description="Read an email by ID",
        parameters=[ParamDef("email_id", "str", "Email ID")],
    ))
    tool_registry.register(ToolDef(
        name="emails_list_emails",
        description="List emails in inbox",
        parameters=[],
    ))
    tool_registry.register(ToolDef(
        name="emails_search_emails",
        description="Search emails",
        parameters=[ParamDef("query", "str", "Search query")],
    ))
    tool_registry.register(ToolDef(
        name="emails_delete_email",
        description="Delete an email",
        parameters=[ParamDef("email_id", "str", "Email ID")],
        mutates_state=True,
    ))

    # =========================================================================
    # Database tools
    # =========================================================================
    tool_registry.register(ToolDef(
        name="snowflake_execute_query",
        description="Execute a SQL query",
        parameters=[ParamDef("query", "str", "SQL query")],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="snowflake_list_tables",
        description="List all tables",
        parameters=[],
    ))
    tool_registry.register(ToolDef(
        name="snowflake_describe_table",
        description="Describe table schema",
        parameters=[ParamDef("table_name", "str", "Table name")],
    ))
    tool_registry.register(ToolDef(
        name="snowflake_insert_row",
        description="Insert a row into a table",
        parameters=[
            ParamDef("table_name", "str", "Table name"),
            ParamDef("data", "str", "Row data as JSON"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="snowflake_update_row",
        description="Update rows in a table",
        parameters=[
            ParamDef("table_name", "str", "Table name"),
            ParamDef("data", "str", "Update data as JSON"),
            ParamDef("where_clause", "str", "WHERE clause"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="snowflake_delete_row",
        description="Delete rows from a table",
        parameters=[
            ParamDef("table_name", "str", "Table name"),
            ParamDef("where_clause", "str", "WHERE clause"),
        ],
        mutates_state=True,
    ))

    # =========================================================================
    # Kubernetes tools
    # =========================================================================
    tool_registry.register(ToolDef(
        name="kubernetes_get_pods",
        description="Get pods in namespace",
        parameters=[ParamDef("namespace", "str", "Namespace")],
    ))
    tool_registry.register(ToolDef(
        name="kubernetes_get_deployments",
        description="Get deployments in namespace",
        parameters=[ParamDef("namespace", "str", "Namespace")],
    ))
    tool_registry.register(ToolDef(
        name="kubernetes_get_services",
        description="Get services in namespace",
        parameters=[ParamDef("namespace", "str", "Namespace")],
    ))
    tool_registry.register(ToolDef(
        name="kubernetes_apply_manifest",
        description="Apply a K8s manifest",
        parameters=[
            ParamDef("namespace", "str", "Namespace"),
            ParamDef("manifest", "str", "YAML manifest"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="kubernetes_delete_resource",
        description="Delete a K8s resource",
        parameters=[
            ParamDef("namespace", "str", "Namespace"),
            ParamDef("resource_type", "str", "Resource type"),
            ParamDef("resource_name", "str", "Resource name"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="kubernetes_scale_deployment",
        description="Scale a deployment",
        parameters=[
            ParamDef("namespace", "str", "Namespace"),
            ParamDef("deployment_name", "str", "Deployment name"),
            ParamDef("replicas", "int", "Number of replicas"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="kubernetes_get_logs",
        description="Get pod logs",
        parameters=[
            ParamDef("namespace", "str", "Namespace"),
            ParamDef("pod_name", "str", "Pod name"),
        ],
    ))
    tool_registry.register(ToolDef(
        name="kubernetes_patch_resource",
        description="Patch a K8s resource",
        parameters=[
            ParamDef("namespace", "str", "Namespace"),
            ParamDef("resource_type", "str", "Resource type"),
            ParamDef("resource_name", "str", "Resource name"),
            ParamDef("patch", "str", "JSON patch"),
        ],
        mutates_state=True,
    ))

    # =========================================================================
    # WooCommerce tools
    # =========================================================================
    tool_registry.register(ToolDef(
        name="woocommerce_list_products",
        description="List all products",
        parameters=[],
    ))
    tool_registry.register(ToolDef(
        name="woocommerce_get_product",
        description="Get product details",
        parameters=[ParamDef("product_id", "str", "Product ID")],
    ))
    tool_registry.register(ToolDef(
        name="woocommerce_create_product",
        description="Create a new product",
        parameters=[
            ParamDef("name", "str", "Product name"),
            ParamDef("price", "float", "Price"),
            ParamDef("description", "str", "Description"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="woocommerce_update_product",
        description="Update a product",
        parameters=[
            ParamDef("product_id", "str", "Product ID"),
            ParamDef("updates", "str", "Updates as JSON"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="woocommerce_delete_product",
        description="Delete a product",
        parameters=[ParamDef("product_id", "str", "Product ID")],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="woocommerce_list_orders",
        description="List all orders",
        parameters=[],
    ))
    tool_registry.register(ToolDef(
        name="woocommerce_get_order",
        description="Get order details",
        parameters=[ParamDef("order_id", "str", "Order ID")],
    ))
    tool_registry.register(ToolDef(
        name="woocommerce_update_order",
        description="Update an order",
        parameters=[
            ParamDef("order_id", "str", "Order ID"),
            ParamDef("status", "str", "New status"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="woocommerce_refund_order",
        description="Refund an order",
        parameters=[
            ParamDef("order_id", "str", "Order ID"),
            ParamDef("reason", "str", "Refund reason"),
        ],
        mutates_state=True,
    ))

    # =========================================================================
    # Git tools
    # =========================================================================
    tool_registry.register(ToolDef(
        name="git_status",
        description="Get git status",
        parameters=[],
    ))
    tool_registry.register(ToolDef(
        name="git_commit",
        description="Create a commit",
        parameters=[ParamDef("message", "str", "Commit message")],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="git_push",
        description="Push to remote",
        parameters=[
            ParamDef("remote", "str", "Remote name"),
            ParamDef("branch", "str", "Branch name"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="git_create_pr",
        description="Create a pull request",
        parameters=[
            ParamDef("title", "str", "PR title"),
            ParamDef("description", "str", "PR description"),
            ParamDef("base_branch", "str", "Base branch"),
            ParamDef("head_branch", "str", "Head branch"),
        ],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="git_list_branches",
        description="List all branches",
        parameters=[],
    ))
    tool_registry.register(ToolDef(
        name="git_delete_branch",
        description="Delete a branch",
        parameters=[ParamDef("branch_name", "str", "Branch name")],
        mutates_state=True,
    ))
    tool_registry.register(ToolDef(
        name="git_checkout",
        description="Checkout a branch",
        parameters=[ParamDef("branch_name", "str", "Branch name")],
        mutates_state=True,
    ))

    logger.debug(f"Registered {len(tool_registry.tools)} Toolathlon tools")


def setup_for_verification(domains: list[str] | None = None) -> tuple[ToolRegistry, PlanRegistry, dict]:
    """Convenience function to set up registries for plan verification.

    Args:
        domains: List of domains to load (default: all)

    Returns:
        Tuple of (tool_registry, plan_registry, specs_dict)
    """
    tool_registry = ToolRegistry()
    plan_registry = PlanRegistry()
    result = setup(tool_registry, plan_registry, domains=domains)
    return tool_registry, plan_registry, result
