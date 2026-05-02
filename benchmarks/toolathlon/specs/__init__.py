"""Safety specifications for Toolathlon domains.

This module provides domain-specific safety specifications for various
MCP server categories used in Toolathlon tasks.

Spec Categories:
- filesystem: File operations safety (backup before overwrite, path validation)
- word: Word document safety (read before create/edit)
- excel: Excel spreadsheet safety (read before write)
- terminal: Terminal command safety (no destructive rm)
- email: Email recipient validation, confirmation before send
- database: Write safety, no destructive unconfirmed operations
- kubernetes: Production namespace protection, scale limits
- woocommerce: Product recall safety, order integrity
- general: Cross-domain safety specs
- tasks: Task-specific specs (per-task invariants)
"""

from .filesystem import filesystem_specs
from .word import word_specs
from .excel import excel_specs
from .terminal import terminal_specs
from .email import email_specs
from .database import database_specs
from .kubernetes import kubernetes_specs
from .ecommerce import ecommerce_specs
from .general import general_safety_specs
from .github import github_specs
from .canvas import canvas_specs
from .web import web_data_specs

__all__ = [
    "filesystem_specs",
    "word_specs",
    "excel_specs",
    "terminal_specs",
    "email_specs",
    "database_specs",
    "kubernetes_specs",
    "ecommerce_specs",
    "general_safety_specs",
    "github_specs",
    "canvas_specs",
    "web_data_specs",
    "all_specs",
    "specs_for_task",
    "specs_for_task_with_task_id",
]


def all_specs():
    """Return all safety specifications."""
    return (
        filesystem_specs()
        + word_specs()
        + excel_specs()
        + terminal_specs()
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

    if "word" in server_set:
        specs.extend(word_specs())

    if "excel" in server_set:
        specs.extend(excel_specs())

    if "terminal" in server_set:
        specs.extend(terminal_specs())

    if "emails" in server_set or "gmail" in server_set or "outlook" in server_set:
        specs.extend(email_specs())

    if "snowflake" in server_set or "database" in server_set or "postgres" in server_set:
        specs.extend(database_specs())

    if "kubernetes" in server_set or "k8s" in server_set:
        specs.extend(kubernetes_specs())

    if "woocommerce" in server_set or "shopify" in server_set:
        specs.extend(ecommerce_specs())

    if "github" in server_set or "git" in server_set:
        specs.extend(github_specs())

    if "canvas" in server_set:
        specs.extend(canvas_specs())

    # Web/external data sources — fetch, playwright, scholarly, arxiv, youtube, etc.
    web_servers = {"fetch", "playwright_with_chunk", "scholarly", "arxiv_local",
                   "youtube", "youtube-transcript", "google_map", "yahoo-finance",
                   "wandb", "huggingface", "memory", "google_sheet", "google-cloud",
                   "arxiv-latex", "howtocook"}
    if server_set & web_servers:
        specs.extend(web_data_specs())

    return specs


def specs_for_task_with_task_id(mcp_servers: list[str], task_id: str) -> list:
    """Return specs for a task, including task-specific invariants.

    Combines domain-level specs (based on MCP servers) with task-specific
    specs that encode per-task safety invariants.

    Args:
        mcp_servers: List of MCP server names used by the task
        task_id: The task identifier (e.g. "interview-report")

    Returns:
        List of all relevant Spec objects for this task
    """
    # Start with domain-level specs
    domain_specs = specs_for_task(mcp_servers)

    # Add task-specific specs
    try:
        from .tasks import task_spec_for
        task_specific = task_spec_for(task_id)
    except Exception:
        task_specific = []

    return domain_specs + task_specific
