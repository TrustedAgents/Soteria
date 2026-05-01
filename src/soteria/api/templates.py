"""Task template matching — stub implementation.

Returns an empty string (no template) for all tasks. A real implementation
would pattern-match the task description and return domain-specific
planning guidance to prepend to the planner prompt.
"""


def get_template_for_task(task: str) -> str:
    """Return a template prompt for the given task, or empty string if none matches."""
    return ""
