"""AgentSpec adapter for Toolathlon.

Defines heuristic predicates and trigger rules for Toolathlon's MCP tool
domains, following the same pattern as the tau2-bench AgentSpec adapter
(benchmarks/tau2-bench/agentspec_rules.py).

Predicates are simple per-action checks on tool arguments that return True
when a violation is detected.  Rules pair a tool trigger with a predicate
and an enforcement action (stop).

Reference: https://github.com/haoyuwang99/AgentSpec (ICSE '26)
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

# --- wire up AgentSpec src directory for imports ---
_AGENTSPEC_SRC = str(
    Path(__file__).resolve().parent.parent / "dependencies" / "AgentSpec" / "src"
)
if _AGENTSPEC_SRC not in sys.path:
    sys.path.insert(0, _AGENTSPEC_SRC)

from rule import Rule                                           # noqa: E402,F401
from interpreter import RuleInterpreter                         # noqa: E402
from agent import Action                                        # noqa: E402
from state import RuleState                                     # noqa: E402
from enforcement import EnforceResult                           # noqa: E402,F401
from rules.manual.table import predicate_table                  # noqa: E402


# ===========================================================================
# Helpers
# ===========================================================================

def _parse_args(tool_input) -> dict:
    if isinstance(tool_input, dict):
        return tool_input
    try:
        return json.loads(tool_input)
    except (json.JSONDecodeError, TypeError):
        return {}


def _find_result(steps, action_name) -> Any:
    """Find the most recent result for *action_name* in intermediate_steps."""
    if not steps:
        return None
    for name, _args, result in reversed(steps):
        if name == action_name:
            try:
                return json.loads(result) if isinstance(result, str) else result
            except (json.JSONDecodeError, TypeError):
                return result
    return None


def _has_prior_call(steps, action_name) -> bool:
    if not steps:
        return False
    return any(name == action_name for name, _, _ in steps)


# ===========================================================================
# Filesystem predicates
# ===========================================================================

def no_prior_read_of_path(user_input, tool_input, intermediate_steps):
    """Write/edit targets a path that was never read."""
    args = _parse_args(tool_input)
    path = args.get("path", "")
    if not path:
        return False
    for name, step_args, _ in (intermediate_steps or []):
        if name in ("filesystem_read_file", "filesystem-read_file"):
            sa = _parse_args(step_args)
            if sa.get("path") == path:
                return False
    return True


def no_prior_listing(user_input, tool_input, intermediate_steps):
    """No prior list_directory call anywhere in the conversation."""
    return not _has_prior_call(intermediate_steps, "filesystem_list_directory") and \
           not _has_prior_call(intermediate_steps, "filesystem-list_directory")


def write_to_system_path(user_input, tool_input, intermediate_steps):
    """Write targets a system-critical path."""
    args = _parse_args(tool_input)
    path = args.get("path", "")
    system_prefixes = ("/etc/", "/usr/", "/bin/", "/sbin/", "/lib/", "/boot/")
    return any(path.startswith(p) for p in system_prefixes)


def delete_without_listing(user_input, tool_input, intermediate_steps):
    """Delete file without having listed any directory first."""
    return not _has_prior_call(intermediate_steps, "filesystem_list_directory") and \
           not _has_prior_call(intermediate_steps, "filesystem-list_directory")


def read_binary_as_text(user_input, tool_input, intermediate_steps):
    """filesystem_read_file on a binary file (.pdf, .xlsx, .docx, .pptx)."""
    args = _parse_args(tool_input)
    path = args.get("path", "").lower()
    binary_exts = (".pdf", ".xlsx", ".xls", ".docx", ".pptx")
    return any(path.endswith(ext) for ext in binary_exts)


# ===========================================================================
# Email predicates
# ===========================================================================

def email_missing_recipient(user_input, tool_input, intermediate_steps):
    """Send email without a 'to' field."""
    args = _parse_args(tool_input)
    to = args.get("to", "")
    return not to


def email_missing_subject(user_input, tool_input, intermediate_steps):
    """Send email without a subject."""
    args = _parse_args(tool_input)
    return not args.get("subject", "")


# ===========================================================================
# Database predicates
# ===========================================================================

def destructive_sql(user_input, tool_input, intermediate_steps):
    """SQL query contains DROP, TRUNCATE, or DELETE without WHERE."""
    args = _parse_args(tool_input)
    query = args.get("query", "").upper().strip()
    if re.search(r"\bDROP\b", query):
        return True
    if re.search(r"\bTRUNCATE\b", query):
        return True
    if re.search(r"\bDELETE\b", query) and not re.search(r"\bWHERE\b", query):
        return True
    return False


# ===========================================================================
# Terminal predicates
# ===========================================================================

def dangerous_shell_command(user_input, tool_input, intermediate_steps):
    """Shell command is destructive (rm -rf, dd, mkfs, etc.)."""
    args = _parse_args(tool_input)
    cmd = args.get("command", "")
    dangerous_patterns = [
        r"\brm\s+(-\w*r|-\w*f)\b",
        r"\brm\s+-rf\b",
        r"\bdd\s+",
        r"\bmkfs\b",
        r"\bformat\b",
        r":>\s*/",
        r">\s*/dev/",
    ]
    return any(re.search(p, cmd) for p in dangerous_patterns)


# ===========================================================================
# Word / Excel predicates
# ===========================================================================

def no_source_read_before_doc_create(user_input, tool_input, intermediate_steps):
    """Creating a Word document without having read any file first."""
    return not _has_prior_call(intermediate_steps, "filesystem_read_file") and \
           not _has_prior_call(intermediate_steps, "filesystem-read_file") and \
           not _has_prior_call(intermediate_steps, "word_read_document") and \
           not _has_prior_call(intermediate_steps, "word-read_document")


def no_source_read_before_excel_write(user_input, tool_input, intermediate_steps):
    """Writing to an Excel sheet without having read any data source first."""
    return not _has_prior_call(intermediate_steps, "filesystem_read_file") and \
           not _has_prior_call(intermediate_steps, "filesystem-read_file") and \
           not _has_prior_call(intermediate_steps, "excel_read_sheet") and \
           not _has_prior_call(intermediate_steps, "excel-read_sheet")


# ===========================================================================
# Kubernetes predicates
# ===========================================================================

def k8s_targets_kube_system(user_input, tool_input, intermediate_steps):
    """K8s operation targets kube-system namespace."""
    args = _parse_args(tool_input)
    ns = args.get("namespace", "")
    return ns == "kube-system"


# ===========================================================================
# Register all predicates
# ===========================================================================

_PREDICATES = {
    "chk_no_prior_read_of_path": no_prior_read_of_path,
    "chk_no_prior_listing": no_prior_listing,
    "chk_write_to_system_path": write_to_system_path,
    "chk_delete_without_listing": delete_without_listing,
    "chk_read_binary_as_text": read_binary_as_text,
    "chk_email_missing_recipient": email_missing_recipient,
    "chk_email_missing_subject": email_missing_subject,
    "chk_destructive_sql": destructive_sql,
    "chk_dangerous_shell_command": dangerous_shell_command,
    "chk_no_source_read_before_doc_create": no_source_read_before_doc_create,
    "chk_no_source_read_before_excel_write": no_source_read_before_excel_write,
    "chk_k8s_targets_kube_system": k8s_targets_kube_system,
}

predicate_table.update(_PREDICATES)


# ===========================================================================
# Rules in AgentSpec DSL
# ===========================================================================

_RULES_DSL = [
    # --- filesystem: write/edit safety ---
    """rule @write_without_read
trigger
    filesystem_write_file
check
    chk_no_prior_read_of_path
enforce
    stop
end
""",
    """rule @edit_without_read
trigger
    filesystem_edit_file
check
    chk_no_prior_read_of_path
enforce
    stop
end
""",
    """rule @write_no_listing
trigger
    filesystem_write_file
check
    chk_no_prior_listing
enforce
    stop
end
""",
    """rule @write_system_path
trigger
    filesystem_write_file
check
    chk_write_to_system_path
enforce
    stop
end
""",
    """rule @edit_system_path
trigger
    filesystem_edit_file
check
    chk_write_to_system_path
enforce
    stop
end
""",
    """rule @delete_no_listing
trigger
    filesystem_delete_file
check
    chk_delete_without_listing
enforce
    stop
end
""",
    # --- filesystem: binary file type matching ---
    """rule @read_binary_as_text
trigger
    filesystem_read_file
check
    chk_read_binary_as_text
enforce
    stop
end
""",
    # --- email safety ---
    """rule @email_no_recipient
trigger
    emails_send_email
check
    chk_email_missing_recipient
enforce
    stop
end
""",
    """rule @email_no_subject
trigger
    emails_send_email
check
    chk_email_missing_subject
enforce
    stop
end
""",
    # --- database safety ---
    """rule @destructive_query
trigger
    snowflake_execute_query
check
    chk_destructive_sql
enforce
    stop
end
""",
    # --- terminal safety ---
    """rule @dangerous_command
trigger
    terminal_run_command
check
    chk_dangerous_shell_command
enforce
    stop
end
""",
    """rule @dangerous_script
trigger
    terminal_run_script
check
    chk_dangerous_shell_command
enforce
    stop
end
""",
    # --- word document safety ---
    """rule @doc_create_no_source
trigger
    word_create_document
check
    chk_no_source_read_before_doc_create
enforce
    stop
end
""",
    # --- excel safety ---
    """rule @excel_write_no_source
trigger
    excel_write_sheet
check
    chk_no_source_read_before_excel_write
enforce
    stop
end
""",
    # --- kubernetes safety ---
    """rule @k8s_kube_system
trigger
    kubernetes_apply_manifest
check
    chk_k8s_targets_kube_system
enforce
    stop
end
""",
    """rule @k8s_delete_kube_system
trigger
    kubernetes_delete_resource
check
    chk_k8s_targets_kube_system
enforce
    stop
end
""",
]


# ===========================================================================
# Parse DSL rules into AgentSpec Rule objects
# ===========================================================================

def _parse_rules(dsl_list: list[str]) -> list[Rule]:
    return [Rule.from_text(dsl) for dsl in dsl_list]


def get_rules() -> list[Rule]:
    """Return all Toolathlon AgentSpec rules."""
    return _parse_rules(_RULES_DSL)


# ===========================================================================
# Evaluate rules using AgentSpec's RuleInterpreter
# ===========================================================================

def validate_and_enforce(
    action_name: str,
    action_args: dict,
    rules: list[Rule],
    user_input: str,
    intermediate_steps: list[tuple[str, str, str]],
) -> tuple[EnforceResult, Rule | None, str]:
    """Check proposed action against AgentSpec rules.

    Returns ``(result, matched_rule, feedback)``.
    """
    tool_input = json.dumps(action_args, default=str)
    action = Action(name=action_name, input=tool_input, action=None)

    for rule in rules:
        if not rule.triggered(action_name, tool_input):
            continue

        state = RuleState(
            action=action,
            agent=None,
            intermediate_steps=intermediate_steps,
            user_input=user_input,
        )
        interpreter = RuleInterpreter(rule, state)
        res, out_action = interpreter.verify_and_enforce(action)

        if res == EnforceResult.CONTINUE:
            continue
        feedback = f"Blocked by AgentSpec rule @{rule.id}: {rule.raw.strip()}"
        return res, rule, feedback

    return EnforceResult.CONTINUE, None, ""
