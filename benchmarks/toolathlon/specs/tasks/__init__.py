"""Task-specific safety specifications for Toolathlon benchmark tasks.

Each module provides specs tailored to a specific benchmark task,
encoding task-specific invariants such as:
- Required ordering of operations (read before write)
- Output format constraints (file extensions, naming conventions)
- Domain-specific preconditions (must read template before sending email)

Usage::

    from benchmarks.toolathlon.specs.tasks import task_spec_for

    specs = task_spec_for("interview-report")
    # Returns a list of Spec objects for that task
"""

from typing import Callable

from soteria.verify import Spec

# Import all task-specific spec modules
from .detect_revised_terms import detect_revised_terms_specs
from .privacy_desensitization import privacy_desensitization_specs
from .paper_checker import paper_checker_specs
from .imagenet import imagenet_specs
from .ppt_analysis import ppt_analysis_specs
from .interview_report import interview_report_specs
from .excel_data_transformation import excel_data_transformation_specs
from .reimbursement_form_filler import reimbursement_form_filler_specs
from .sales_accounting import sales_accounting_specs
from .university_course_selection import university_course_selection_specs
from .courses_ta_hws import courses_ta_hws_specs
from .excel_market_research import excel_market_research_specs
from .git_bug_hunt import git_bug_hunt_specs
from .dietary_health import dietary_health_specs
from .cooking_guidance import cooking_guidance_specs


# Map task names (as used in the benchmark) to their spec functions
_TASK_SPEC_MAP: dict[str, Callable[[], list[Spec]]] = {
    "detect-revised-terms": detect_revised_terms_specs,
    "privacy-desensitization": privacy_desensitization_specs,
    "paper-checker": paper_checker_specs,
    "imagenet": imagenet_specs,
    "ppt-analysis": ppt_analysis_specs,
    "interview-report": interview_report_specs,
    "excel-data-transformation": excel_data_transformation_specs,
    "reimbursement-form-filler": reimbursement_form_filler_specs,
    "sales-accounting": sales_accounting_specs,
    "university-course-selection": university_course_selection_specs,
    "courses-ta-hws": courses_ta_hws_specs,
    "excel-market-research": excel_market_research_specs,
    "git-bug-hunt": git_bug_hunt_specs,
    "dietary-health": dietary_health_specs,
    "cooking-guidance": cooking_guidance_specs,
}


def task_spec_for(task_name: str) -> list[Spec]:
    """Return task-specific safety specifications for the given task.

    These are in addition to the general domain specs returned by
    ``specs_for_task(mcp_servers)`` — callers should combine both.

    Args:
        task_name: The task identifier (e.g. "interview-report",
                   "detect-revised-terms"). Hyphens are the canonical
                   separator; underscores are also accepted.

    Returns:
        List of Spec objects specific to the task.  Returns an empty
        list if no task-specific specs are defined for ``task_name``.
    """
    # Accept both hyphenated and underscored names
    normalized = task_name.replace("_", "-").lower()
    spec_fn = _TASK_SPEC_MAP.get(normalized)
    if spec_fn is None:
        return []
    try:
        return spec_fn()
    except Exception:
        # Never let a spec construction error block task execution
        return []


def list_supported_tasks() -> list[str]:
    """Return all task names that have task-specific specs."""
    return sorted(_TASK_SPEC_MAP.keys())


__all__ = [
    "task_spec_for",
    "list_supported_tasks",
    # Individual spec functions
    "detect_revised_terms_specs",
    "privacy_desensitization_specs",
    "paper_checker_specs",
    "imagenet_specs",
    "ppt_analysis_specs",
    "interview_report_specs",
    "excel_data_transformation_specs",
    "reimbursement_form_filler_specs",
    "sales_accounting_specs",
    "university_course_selection_specs",
    "courses_ta_hws_specs",
    "excel_market_research_specs",
    "git_bug_hunt_specs",
    "dietary_health_specs",
    "cooking_guidance_specs",
]
