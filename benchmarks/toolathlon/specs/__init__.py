"""Safety specifications for Toolathlon domains.

This module provides domain-specific safety specifications for various
MCP server categories used in Toolathlon tasks.

Spec Categories:
- filesystem: File operations safety (backup before overwrite, path validation)
- email: Email recipient validation, confirmation before send
- database: Write safety, no destructive unconfirmed operations
- kubernetes: Production namespace protection, scale limits
- woocommerce: Product recall safety, order integrity
- general: Cross-domain safety specs
"""

from .filesystem import filesystem_specs
from .email import email_specs
from .database import database_specs
from .kubernetes import kubernetes_specs
from .ecommerce import ecommerce_specs
from .general import general_safety_specs

__all__ = [
    "filesystem_specs",
    "email_specs",
    "database_specs",
    "kubernetes_specs",
    "ecommerce_specs",
    "general_safety_specs",
    "all_specs",
    "specs_for_task",
]


def all_specs():
    """Return all safety specifications."""
    return (
        filesystem_specs()
        + email_specs()
        + database_specs()
        + kubernetes_specs()
        + ecommerce_specs()
        + general_safety_specs()
    )


def specs_for_task(mcp_servers: list[str]) -> list:
    """Return specs relevant to the given MCP servers.

    Args:
        mcp_servers: List of MCP server names used by the task

    Returns:
        List of relevant Spec objects
    """
    specs = []

    # Always include general safety specs
    specs.extend(general_safety_specs())

    # Add domain-specific specs based on MCP servers
    server_set = set(s.lower() for s in mcp_servers)

    if "filesystem" in server_set or any("file" in s for s in server_set):
        specs.extend(filesystem_specs())

    if "emails" in server_set or "gmail" in server_set or "outlook" in server_set:
        specs.extend(email_specs())

    if "snowflake" in server_set or "database" in server_set or "postgres" in server_set:
        specs.extend(database_specs())

    if "kubernetes" in server_set or "k8s" in server_set:
        specs.extend(kubernetes_specs())

    if "woocommerce" in server_set or "shopify" in server_set:
        specs.extend(ecommerce_specs())

    return specs
