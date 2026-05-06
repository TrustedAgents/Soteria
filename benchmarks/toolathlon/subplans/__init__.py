"""Reusable sub-plan templates for Toolathlon benchmark tasks.

This module provides task-specific and category-specific sub-plan templates
in Python-syntax plan DSL format.  These can be:

1. Used as starting-point templates for the LLM planner
2. Registered as compiled sub-plans in the PlanRegistry for the agent to invoke
3. Embedded directly into generated plans as verified building blocks

Sub-plan categories:
- ``file_operations``: Read/write/rename/transform file patterns
- ``word_document``: Word doc creation/editing patterns
- ``excel_operations``: Excel read/write/transform patterns
- ``pdf_extraction``: PDF reading and data extraction patterns

Usage::

    from benchmarks.toolathlon.subplans import get_subplan_templates

    # Get all templates for a task
    templates = get_subplan_templates("reimbursement-form-filler")
    for name, plan_source in templates.items():
        print(f"Sub-plan: {name}")
        print(plan_source)
"""

from .file_operations import get_file_operation_subplans
from .word_document import get_word_document_subplans
from .excel_operations import get_excel_operation_subplans
from .pdf_extraction import get_pdf_extraction_subplans


# Task-to-category mapping: which sub-plan categories are relevant per task
_TASK_CATEGORIES: dict[str, list[str]] = {
    "detect-revised-terms": ["file_operations", "pdf_extraction"],
    "privacy-desensitization": ["file_operations"],
    "paper-checker": ["file_operations", "pdf_extraction"],
    "imagenet": ["file_operations", "pdf_extraction"],
    "ppt-analysis": ["file_operations"],
    "interview-report": ["file_operations", "word_document"],
    "excel-data-transformation": ["file_operations", "excel_operations"],
    "reimbursement-form-filler": ["file_operations", "pdf_extraction", "excel_operations"],
    "sales-accounting": ["file_operations", "excel_operations"],
    "university-course-selection": ["file_operations", "pdf_extraction", "excel_operations"],
    "courses-ta-hws": ["file_operations", "excel_operations"],
    "excel-market-research": ["file_operations", "excel_operations"],
    "git-bug-hunt": ["file_operations"],
    "dietary-health": ["file_operations", "excel_operations"],
    "cooking-guidance": ["file_operations"],
}

_CATEGORY_GETTERS = {
    "file_operations": get_file_operation_subplans,
    "word_document": get_word_document_subplans,
    "excel_operations": get_excel_operation_subplans,
    "pdf_extraction": get_pdf_extraction_subplans,
}


def get_subplan_templates(task_name: str) -> dict[str, str]:
    """Return sub-plan templates relevant to the given task.

    Args:
        task_name: The task identifier (e.g. "interview-report",
                   "excel-data-transformation"). Hyphens and underscores
                   are both accepted.

    Returns:
        Dictionary mapping sub-plan names to their DSL source strings.
        Returns an empty dict if no sub-plans are defined for the task.
    """
    normalized = task_name.replace("_", "-").lower()
    categories = _TASK_CATEGORIES.get(normalized, [])

    templates: dict[str, str] = {}
    for category in categories:
        getter = _CATEGORY_GETTERS.get(category)
        if getter:
            try:
                templates.update(getter())
            except Exception:
                pass  # Never let template loading block task execution
    return templates


def get_all_subplans_by_category() -> dict[str, dict[str, str]]:
    """Return all sub-plan templates organized by category.

    Returns:
        Dictionary mapping category names to dicts of plan_name → source.
    """
    return {
        category: getter()
        for category, getter in _CATEGORY_GETTERS.items()
    }


def list_supported_tasks() -> list[str]:
    """Return all task names that have sub-plan templates."""
    return sorted(_TASK_CATEGORIES.keys())


def register_subplans(
    task_name: str,
    tool_registry,
    plan_registry,
) -> list[str]:
    """Compile and register task-relevant subplans into a PlanRegistry.

    Args:
        task_name: The task identifier (e.g. "interview-report").
        tool_registry: Soteria ToolRegistry with MCP tools already registered.
        plan_registry: Soteria PlanRegistry to populate with compiled subplans.

    Returns:
        List of registered subplan names.
    """
    from soteria.plan import Plan
    from loguru import logger

    templates = get_subplan_templates(task_name)
    registered: list[str] = []

    for plan_name, source in templates.items():
        if plan_name in plan_registry.plans():
            continue
        try:
            Plan.parse_from(source, tool_registry, plan_registry)
            registered.append(plan_name)
        except Exception as e:
            logger.warning(f"Failed to register subplan '{plan_name}': {e}")

    if registered:
        logger.info(f"Registered {len(registered)} subplans for task '{task_name}': {registered}")
    return registered


__all__ = [
    "get_subplan_templates",
    "get_all_subplans_by_category",
    "list_supported_tasks",
    "register_subplans",
    "get_file_operation_subplans",
    "get_word_document_subplans",
    "get_excel_operation_subplans",
    "get_pdf_extraction_subplans",
]
