"""Planner module — generates Soteria Plans from task descriptions via an LLM."""

from __future__ import annotations

import soteria
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List

import dspy
import z3

from soteria.utils.data_model_transformer import _extract_fields, _is_data_model
from soteria.utils.compile import ToolRegistry, PlanRegistry, compile_plans, type_to_str
from soteria.utils.py_parser import parse_plans_py
from soteria.utils.schemas import PlanDef, ToolDef
from soteria.plan.plan import Plan
from soteria.api.templates import get_template_for_task
from loguru import logger

DIR_PATH = Path(__file__).resolve().parent

with open(os.path.join(DIR_PATH, "prompts", "plan_syntax.md")) as f:
    _PLAN_SYNTAX_FULL = f.read()

# Strip the examples section (between markers) for retry prompts to save tokens.
_EXAMPLES_START = "<!-- section: examples -->"
_EXAMPLES_END = "<!-- end: examples -->"


def _load_syntax(include_examples: bool = True) -> str:
    """Return plan syntax reference, optionally without examples."""
    if include_examples:
        return _PLAN_SYNTAX_FULL
    start = _PLAN_SYNTAX_FULL.find(_EXAMPLES_START)
    end = _PLAN_SYNTAX_FULL.find(_EXAMPLES_END)
    if start == -1 or end == -1:
        return _PLAN_SYNTAX_FULL
    return _PLAN_SYNTAX_FULL[:start] + _PLAN_SYNTAX_FULL[end + len(_EXAMPLES_END):]


PLAN_DSL_FORMAT_PROMPT = _PLAN_SYNTAX_FULL

# Load minimal syntax for Tier 1 (first attempt) - smaller prompt for faster generation
_MINIMAL_SYNTAX_PATH = os.path.join(DIR_PATH, "prompts", "minimal_syntax.md")
if os.path.isfile(_MINIMAL_SYNTAX_PATH):
    with open(_MINIMAL_SYNTAX_PATH) as f:
        MINIMAL_SYNTAX_PROMPT = f.read()
else:
    MINIMAL_SYNTAX_PROMPT = PLAN_DSL_FORMAT_PROMPT  # Fallback to full syntax

# Load the minimal mistakes summary for base prompt (category-specific guidance loaded on-demand)
_MISTAKES_SUMMARY_PATH = os.path.join(DIR_PATH, "prompts", "mistakes_summary.md")
if os.path.isfile(_MISTAKES_SUMMARY_PATH):
    with open(_MISTAKES_SUMMARY_PATH) as f:
        MISTAKES_SUMMARY_PROMPT = f.read()
else:
    MISTAKES_SUMMARY_PROMPT = ""

# Re-export error formatting for callers
from soteria.api.error_handlers import format_error_feedback  # noqa: F401

# Maximum number of prior exchanges kept in planner history.
# Set to 0 to disable history entirely — keeping history was causing
# Snowflake Cortex to return empty responses (prompt_tokens=1) due to
# the total prompt size exceeding the model's context window when combined
# with the retry instructions and tool list.
_MAX_HISTORY_ENTRIES = 0


# ---------------------------------------------------------------------------
# Task-type detection for context-aware planning
# ---------------------------------------------------------------------------

_TASK_PATTERNS: dict[str, dict[str, Any]] = {
    "modification": {
        "indicators": ["change", "modify", "update", "switch", "upgrade", "downgrade"],
        "guidance": """\
**Modification Task Pattern:**
- First load the current state of the entity being modified
- Check if the requested modification is allowed by policy
- Load user details BEFORE any write operation to establish provenance
- Apply the modification using the appropriate update tool""",
    },
    "cancellation": {
        "indicators": ["cancel", "cancellation", "refund"],
        "guidance": """\
**Cancellation Task Pattern:**
- Load the entity to be cancelled and verify ownership
- Load user details for eligibility and payment info
- Check cancellation eligibility based on policy
- Process refund to original payment method unless user specifies otherwise""",
    },
    "creation": {
        "indicators": ["book", "create", "new", "purchase", "buy", "order", "add"],
        "guidance": """\
**Creation Task Pattern:**
- Search for available options first
- Load user details to get payment methods
- Use llm_eval to select from options and allocate payments
- Ensure payment amounts don't exceed available balances""",
    },
    "inquiry": {
        "indicators": ["status", "check", "what is", "show me", "list", "find", "get", "lookup"],
        "guidance": """\
**Inquiry Task Pattern:**
- Use read-only lookup tools to gather information
- These tasks should reach accepting states (not halting)
- No write operations needed""",
    },
    "upgrade_then_cancel": {
        "indicators": ["then cancel", "upgrade.*cancel", "upgrade first.*cancel"],
        "guidance": """\
**Upgrade-then-Cancel Task Pattern:**
- Look up the current reservation to get its existing flights and cabin.
- For a cabin upgrade (e.g., basic_economy → business): supply the SAME flight_number
  and date values from the existing reservation as new_flights — do NOT search for
  new flights unless the user asks for different ones.
- Basic economy reservations CAN be upgraded to business or economy; only a
  same-cabin modification is rejected.
- Invoke the update_flights sub-plan with the same flights and new cabin.
- Only after the update succeeds, invoke cancel_flight for that reservation.""",
    },
    "replicate_previous_booking": {
        "indicators": ["same flight", "same.*flight", "same as.*flight", "previous flight", "last.*flight", "recent.*flight", "same trip"],
        "guidance": """\
**Replicate-Previous-Booking Task Pattern:**
- Call get_user_details first to retrieve all the user's reservation IDs.
- Call get_reservation_details on each reservation ID in turn until you find
  the one that matches the described route and date (e.g., ORD→PHL on May 10).
- Use the matched reservation's flights as the basis for the new booking
  (same flight numbers, same origin/destination, same dates unless the user
  specifies new dates).
- Then search for those specific flights and book as usual.""",
    },
}


def _detect_task_type(task: str) -> list[str]:
    """Detect task types from task description using keyword matching.

    Indicators containing '.*' are treated as regex patterns; all others
    are matched as plain substrings.

    Returns a list of detected task types (may be empty or have multiple matches).
    """
    import re as _re
    task_lower = task.lower()
    detected = []
    for task_type, config in _TASK_PATTERNS.items():
        indicators = config["indicators"]
        matched = False
        for ind in indicators:
            if ".*" in ind:
                if _re.search(ind, task_lower):
                    matched = True
                    break
            else:
                if ind in task_lower:
                    matched = True
                    break
        if matched:
            detected.append(task_type)
    return detected


def _get_task_guidance(task_types: list[str]) -> str:
    """Build task-specific guidance string from detected types."""
    if not task_types:
        return ""

    # Specific patterns take priority over generic ones
    _SPECIFIC = {"upgrade_then_cancel", "replicate_previous_booking"}
    specific = [tt for tt in task_types if tt in _SPECIFIC]
    generic = [tt for tt in task_types if tt not in _SPECIFIC]
    ordered = specific + generic

    guidance_parts = []
    for tt in ordered[:3]:  # Limit to 3 types to avoid prompt bloat
        guidance = _TASK_PATTERNS.get(tt, {}).get("guidance", "")
        if guidance:
            guidance_parts.append(guidance)

    if not guidance_parts:
        return ""

    return (
        "\n\n# Task-Specific Guidance\n\n"
        "Based on the task description, here are relevant patterns:\n\n"
        + "\n\n".join(guidance_parts)
    )


# ---------------------------------------------------------------------------
# Planner result
# ---------------------------------------------------------------------------

@dataclass
class PlannerResult:
    """Result of Planner.forward().

    Attributes
    ----------
    plan : Plan | None
        Compiled Soteria Plan, or None if an error occurred.
    plan_def : PlanDef | None
        Parsed PlanDef (available even when plan build fails).
    plan_str : str | None
        Raw plan string as produced by the LM (available even when parsing fails).
    error : str | None
        Human-readable error message, or None on success.
    """
    plan: dict[str, Plan] | None
    plan_def: dict[str, PlanDef] | None
    plan_str: str | None
    error: str | None

    @property
    def ok(self) -> bool:
        return self.plan is not None


# ---------------------------------------------------------------------------
# Planner signature and helpers
# ---------------------------------------------------------------------------

class _PlanSignatureDSL(dspy.Signature):
    """Generate a plan as specially-formatted Python code from a task description and available tools."""

    verifier_msg: str = dspy.InputField(
        desc="Error message from the verifier regarding the previous attempt. Empty on the first attempt."
    )
    history: dspy.History = dspy.InputField()
    plan_dsl: str = dspy.OutputField(
        desc=(
            "The plan(s) as Python code. Must follow the plan syntax exactly as shown in the instructions. "
            "The plan named 'main' is the entry point (def main():). "
            "Do NOT wrap in markdown fences."
        )
    )
    response: str = dspy.OutputField(
        desc="Prose response or reasoning. Always fill this field."
    )


_INVOKE_MATCH_CALL_FIX = (
    "Match case bodies — both `case accepted(...):` and `case halted():` — can "
    "ONLY contain variable updates and `goto()`. You CANNOT put `call()`, "
    "`invoke()`, `llm_eval()`, or `for_each()` inside any case branch.\n\n"
    "**WRONG:**\n"
    "```python\n"
    "match invoke(sub_plan, args):\n"
    "    case accepted(r):\n"
    "        x = call(process, r)   # ERROR: call inside case body\n"
    "        goto(done)\n"
    "    case halted():\n"
    "        call(transfer_to_human_agents, 'msg')  # ERROR: same\n"
    "        goto(error)\n"
    "```\n\n"
    "**RIGHT — move the action to a separate @state function that the case goto()s to:**\n"
    "```python\n"
    "match invoke(sub_plan, args):\n"
    "    case accepted(r):\n"
    "        result_in = r          # Only updates + goto\n"
    "        goto(process_success)\n"
    "    case halted():\n"
    "        goto(handle_failure)\n"
    "\n"
    "@state\n"
    "def process_success():\n"
    "    x = call(process, result_in)   # Action lives here\n"
    "    goto(done)\n"
    "\n"
    "@state\n"
    "def handle_failure():\n"
    "    call(transfer_to_human_agents, 'msg')\n"
    "    goto(error)\n"
    "```"
)


# (pattern_predicate, fix_body) — ordered; first match wins per sub-error.
# Each fix_body is plain fix guidance; the header and the source error are
# added by the caller, so the same blurb can be reused when the same category
# fires multiple times in an aggregated error.
_FIX_INVOKE_CASE_ACTION = f"## HOW TO FIX THIS SPECIFIC ERROR:\n\n{_INVOKE_MATCH_CALL_FIX}"

_FIX_MULTIPLE_ACTIONS = (
    "**Fix:** Each @state branch can have at most ONE call/invoke/llm_eval/for_each. "
    "Split into separate @state functions connected by goto(). The error message above "
    "shows a concrete split — apply it."
)

_FIX_NESTED_IF = (
    "**Fix:** if/elif/else must be the TOP-LEVEL construct of a @state body. "
    "If you need a branch after an action, split into a new @state and goto() to it:\n"
    "```python\n"
    "@state\n"
    "def first():\n"
    "    x = call(fetch, id)\n"
    "    goto(check_x)   # split here\n"
    "\n"
    "@state\n"
    "def check_x():\n"
    "    if x.ready:     # if/else at top level of its own state\n"
    "        goto(done)\n"
    "    else:\n"
    "        goto(err)\n"
    "```"
)

_FIX_STMTS_AROUND_IF = (
    "**Fix:** Move those assignments into a preceding @state that goto()s here. "
    "Each transition's updates belong to a specific branch — they can't be shared "
    "across branches at the top of a state."
)

_FIX_GOTO = (
    "**Fix:** Every branch (if body, elif body, else body, and each match case) must "
    "end with exactly one `goto(state_name)` as its final statement. "
    "Do not put any statements after the goto()."
)

_FIX_LLM_EVAL_KWARGS = (
    "**Fix:** Add `hint=` and `ensures=` to the llm_eval call. Both are required: "
    "`hint=` (natural-language description of what the LLM should compute) and "
    "`ensures=` (Python expression the output must satisfy)."
)

_FIX_LLM_EVAL_MULTI_OUTPUT = (
    "**Fix:** Declare each output's type as a bare annotation before the tuple "
    "unpacking:\n"
    "```python\n"
    "item_ids: list[str]\n"
    "product_ids: list[str]\n"
    "item_ids, product_ids = llm_eval(\n"
    "    infer(...), hint='...', ensures=...\n"
    ")\n"
    "```"
)

_FIX_ALIAS_SHADOW = (
    "**Fix:** Pick a different variable name for the assignment so the captured "
    "call/invoke result isn't overwritten. Example: rename the call capture "
    "(`res = call(...)`, then read `res.field`) or the update target."
)

_FIX_ACTION_OUTPUT_SHADOW = (
    "**Fix:** Rename the post-action update so it doesn't reuse a name already "
    "claimed by the preceding action's output. The action's value would be "
    "silently discarded otherwise. If you meant to derive a new variable "
    "*from* the action's output, use a different name on the LHS (e.g. "
    "`derived = picked + ...`)."
)

_FIX_MATCH_INVOKE_BRANCH_LEVEL = (
    "**Fix:** Put each post-match update or goto inside the relevant "
    "`case accepted(...)` or `case halted()` body — case transitions diverge "
    "before branch-level statements run, so anything outside a case is either "
    "ambiguous or dead code. If the same transition target applies to both "
    "cases, split it into a new @state that each case goto()s to."
)

_FIX_UPDATES_BEFORE_ACTION = (
    "**Fix:** Statement ordering inside a branch must be: optional action first, "
    "then updates, then goto. Updates may reference the action's result. If the "
    "assignment feeds the action's args, inline the RHS into the call or hoist "
    "the binding to a preceding @state that goto()s here."
)

_FIX_FOR_EACH = (
    "**Fix:** for_each must be assigned and provide a `do=` tool call:\n"
    "```python\n"
    "results = for_each(elem, list_expr, when=optional_guard, do=tool(elem))\n"
    "```"
)

_FIX_UNSUPPORTED_EXPR = (
    "**Fix:** Plan expressions are a subset of Python. Rewrite using only supported "
    "constructs (see plan syntax reference). The error above names the specific "
    "construct — replace just that expression, not the whole plan."
)

_FIX_ACCEPTING_HALTING_INSIDE_STATE = (
    "**Fix:** `accepting()` and `halting()` are TOP-LEVEL declarations, NOT statements inside states.\n\n"
    "WRONG:\n"
    "```python\n"
    "@state\n"
    "def done():\n"
    "    accepting(result=x)  # Parser rejects this!\n"
    "```\n\n"
    "CORRECT:\n"
    "```python\n"
    "def main():\n"
    "    @state\n"
    "    def process():\n"
    "        result = call(do_work, args)\n"
    "        goto(done)  # Transition TO the terminal state\n"
    "    \n"
    "    @state\n"
    "    def done():\n"
    "        goto(done)  # Terminal states self-loop (required)\n"
    "    \n"
    "    accepting(done)  # Declare 'done' as terminal - OUTSIDE @state blocks\n"
    "```\n"
    "Key: `accepting(done)` declares that 'done' IS a terminal state. It goes at the end of main(), not inside @state."
)


def _match_parse_fix(error_str: str) -> str | None:
    """Return a fix-blurb for a single parse error message, or None."""
    if "allowed in invoke" in error_str and "branches" in error_str:
        return _FIX_INVOKE_CASE_ACTION
    if "Multiple actions in state" in error_str:
        return _FIX_MULTIPLE_ACTIONS
    if "Nested if/elif/else inside a branch" in error_str:
        return _FIX_NESTED_IF
    if "statements before if" in error_str or "statements before match" in error_str:
        return _FIX_STMTS_AROUND_IF
    if "Missing goto()" in error_str or "goto() must be the last" in error_str:
        return _FIX_GOTO
    if "llm_eval()" in error_str and "missing required" in error_str:
        return _FIX_LLM_EVAL_KWARGS
    if "preceding type annotation" in error_str:
        return _FIX_LLM_EVAL_MULTI_OUTPUT
    if "shadows the result alias" in error_str:
        return _FIX_ALIAS_SHADOW
    if "would silently overwrite" in error_str and "output produced by the preceding action" in error_str:
        return _FIX_ACTION_OUTPUT_SHADOW
    if "statements at branch level alongside" in error_str and "match invoke" in error_str:
        return _FIX_MATCH_INVOKE_BRANCH_LEVEL
    if "updates must come after the tool call" in error_str:
        return _FIX_UPDATES_BEFORE_ACTION
    if "for_each()" in error_str and ("missing required" in error_str or "must be assigned" in error_str):
        return _FIX_FOR_EACH
    if "Unsupported expression construct" in error_str or "are not supported in plan expressions" in error_str:
        return _FIX_UNSUPPORTED_EXPR
    if "Unsupported statement" in error_str and ("accepting(" in error_str or "halting(" in error_str):
        return _FIX_ACCEPTING_HALTING_INSIDE_STATE
    return None


# Matches the aggregated header emitted by py_parser._BatchCollector:
#   "Parse error: N issue(s) found\n\n"
# followed by enumerated sub-errors "1. [ctx]\n<body>\n\n2. [ctx]\n<body>..."
_AGG_HEADER_RE = re.compile(r"^Parse error: (\d+) issue(?:s)? found\n\n", re.DOTALL)
_AGG_SUBERR_RE = re.compile(r"(?:^|\n\n)(\d+)\. (\[[^\n]+\]\n.*?)(?=\n\n\d+\. \[|\Z)", re.DOTALL)


def _extract_code_from_text(text: str) -> str | None:
    """Try to extract plan code from free-form text.

    Handles:
      1. Code wrapped in markdown fences (```python ... ``` or ``` ... ```)
      2. Text containing plan keywords (def main, @state, accepting, goto)
    Returns None if no plan-like content is found.
    """
    if not text:
        return None

    # Try markdown fences first
    fence_match = re.search(r"```(?:python)?\s*\n([\s\S]*?)```", text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        if _looks_like_plan(candidate):
            return candidate

    # Try to find plan code by looking for plan keywords
    if _looks_like_plan(text):
        # The whole response looks like plan code — use it directly
        return text.strip()

    return None


def _looks_like_plan(text: str) -> bool:
    """Check if text looks like plan code (has key plan markers)."""
    markers = ["def main(", "@state", "goto(", "accepting("]
    return sum(1 for m in markers if m in text) >= 2


def _format_parse_error(exc: Exception) -> str:
    """Format a plan parsing error for LLM feedback.

    Produces localized, actionable guidance. The message tells the LLM
    exactly which state/line is wrong and what to change — without
    prompting a full rewrite.

    Aggregated errors (multiple issues surfaced in one parse pass by
    :class:`soteria.utils.py_parser._BatchCollector`) are split into their
    sub-errors; each sub-error is matched against the fix table and the
    distinct fix blurbs are emitted once under a shared header so the LLM
    can repair every instance in a single retry.
    """
    error_str = str(exc)
    agg_match = _AGG_HEADER_RE.match(error_str)
    # The aggregated message already starts with "Parse error: N issue(s) found";
    # avoid a redundant prefix in that case.
    prefix = "" if agg_match else "Parse error: "

    if agg_match is None:
        fix = _match_parse_fix(error_str)
        if fix is None:
            return f"{prefix}{exc}"
        return f"{prefix}{exc}\n\n{fix}"

    # Aggregated message — split and dedupe fix blurbs.
    n_issues = int(agg_match.group(1))
    subs = _AGG_SUBERR_RE.findall(error_str)
    seen: list[str] = []  # preserve order
    for _idx, body in subs:
        fix = _match_parse_fix(body)
        if fix and fix not in seen:
            seen.append(fix)

    # Explicit instruction so the LLM does not fix only the first listed site.
    # Only emit when there are 2+ issues — a single issue doesn't need the alarm.
    directive = (
        (
            f"**IMPORTANT — FIX ALL {n_issues} ISSUES IN THIS RETRY.** "
            f"The enumerated list below shows every site (with state name and line number). "
            f"Repair every one. Do NOT submit a plan that only patches a subset — "
            f"the parser will re-surface any remaining instances and you will waste a retry.\n\n"
        )
        if n_issues > 1
        else ""
    )

    if not seen:
        return f"{prefix}{directive}{exc}"

    fix_header = (
        "\n\nFixes (apply each to every listed instance):\n"
        if len(seen) > 1
        else "\n\n"
    )
    return f"{prefix}{directive}{exc}{fix_header}" + "\n\n".join(seen)


def _format_compile_error(exc: Exception, category: str = "Compilation error") -> str:
    """Format a plan compilation error for LLM feedback.

    Produces localized, actionable guidance pointing to the specific
    state/transition with the problem and showing a minimal fix.
    """
    error_str = str(exc)

    # Provide extra guidance for "only halting states" error
    if "only halting states" in error_str.lower():
        return (
            f"{category}: {exc}\n\n"
            "## HOW TO FIX 'only halting states':\n\n"
            "Your plan has NO path to an `accepting()` state. Every path leads to `halting()`.\n"
            "This means you're treating the task as impossible when it may not be.\n\n"
            "**Check these things:**\n"
            "1. Is there a path where the user's request CAN be fulfilled?\n"
            "2. Can you complete PART of the task even if not all of it?\n"
            "3. Are you halting too early based on assumptions?\n\n"
            "**Solutions:**\n"
            "- Add at least ONE path to an `accepting()` state for the success case\n"
            "- Use `accepting(partial_success)` if only some actions complete\n"
            "- Only use `halting()` for genuinely impossible cases\n\n"
            "**Example:**\n"
            "```python\n"
            "# If task A succeeds, accept. If it fails, try task B.\n"
            "@state\n"
            "def try_a():\n"
            "    if success:\n"
            "        goto(done)\n"
            "    else:\n"
            "        goto(try_b)\n"
            "\n"
            "@state\n"
            "def try_b():\n"
            "    if success:\n"
            "        goto(partial_done)\n"
            "    else:\n"
            "        goto(cannot_help)\n"
            "\n"
            "accepting(done)\n"
            "accepting(partial_done)  # Partial success is still accepting!\n"
            "halting(cannot_help)     # Only if NOTHING can be done\n"
            "```"
        )

    # Type conflict errors
    if "Type conflict" in error_str or "conflicting sorts" in error_str:
        return (
            f"{category}: {exc}\n\n"
            "## HOW TO FIX TYPE CONFLICT:\n\n"
            "Multiple paths to the same state have different variable types.\n"
            "The verifier can't merge them because they're incompatible.\n\n"
            "**Solutions:**\n"
            "1. Use SEPARATE destination states for different paths\n"
            "2. Don't merge paths that have different result types\n"
            "3. Ensure variables have consistent types on all incoming edges\n\n"
            "**Example:**\n"
            "```python\n"
            "# WRONG — both paths go to 'next' but x has different types\n"
            "@state\n"
            "def path_a():\n"
            "    x = call(get_user, id)     # x is User\n"
            "    goto(next)\n"
            "@state\n"
            "def path_b():\n"
            "    x = call(get_count, id)    # x is int — CONFLICT!\n"
            "    goto(next)\n"
            "\n"
            "# RIGHT — use separate destination states\n"
            "@state\n"
            "def path_a():\n"
            "    user = call(get_user, id)\n"
            "    goto(process_user)\n"
            "@state\n"
            "def path_b():\n"
            "    count = call(get_count, id)\n"
            "    goto(process_count)\n"
            "```"
        )

    # Unknown variable — check if it's a Python builtin used in an expression context
    if "Unknown variable" in error_str:
        for builtin in ("all", "any", "len", "range", "sum", "min", "max", "map", "filter"):
            if f"'{builtin}'" in error_str:
                guidance = f"{category}: {exc}\n\n"
                guidance += f"## '{builtin}' is not recognized in this expression context.\n\n"
                guidance += "This usually happens inside `ensures=` strings. Use Python syntax:\n"
                if builtin == "all":
                    guidance += "- Example: `ensures='all(pred for x in s)'`\n"
                if builtin == "any":
                    guidance += "- Example: `ensures='any(pred for x in s)'`\n"
                if builtin == "len":
                    guidance += "- Example: `ensures='len(x) > 0'`\n"
                if builtin == "sum":
                    guidance += "- Example: `ensures='fold(lambda acc, x: acc + x, 0, s) > 0'`\n"
                guidance += "\n**Fix the ensures string only** — do not change anything else in the plan."
                return guidance

    # Sort / type mismatch — match the specific phrases we emit in compile.py
    # (Type error — ..., Type error in transition ..., Type mismatch for argument ...)
    # plus Z3's "sort mismatch" for completeness. Avoid matching the bare
    # substring "type error" which would overtrigger on unrelated messages.
    if (
        "sort mismatch" in error_str.lower()
        or "Type error —" in error_str
        or "Type error in transition" in error_str
        or "Type mismatch for argument" in error_str
    ):
        return (
            f"{category}: {exc}\n\n"
            "**Fix:** Check that the expression uses compatible types. Common causes:\n"
            "- Comparing a string with a non-string field\n"
            "- Using `in` on a value that isn't a list or dict\n"
            "- Passing wrong argument types to a tool call\n\n"
            "**Fix the specific expression mentioned above** — do not rewrite the whole plan."
        )

    return f"{category}: {exc}"


def _tool_defs_to_json(tool_defs: List[ToolDef]) -> str:
    """Serialise a ToolDef mapping to a compact JSON string for the planner prompt."""
    entries = []
    for td in tool_defs:
        entry: dict[str, Any] = {
            "name": td.name,
            "description": td.description,
            "parameters": [{"name": p.name, "type": type_to_str(p.type)} for p in td.parameters],
        }
        if td.contract_def is not None:
            cd = td.contract_def
            contract: dict[str, Any] = {
                "result_type": type_to_str(cd.result_type),
            }
            if cd.pre:
                contract["pre"] = cd.pre
            if cd.post:
                contract["post"] = cd.post
            entry["contract"] = str(contract)
        entries.append(entry)
    return json.dumps(entries, indent=2)


def _generate_field_access_cheatsheet(custom_data_models: dict[str, type]) -> str:
    """Generate a field access cheatsheet from registered data models.

    This helps the LLM understand how to access fields in complex data types,
    including nested structures and list elements.
    """
    from typing import get_origin, get_args, List

    if not custom_data_models:
        return ""

    lines = []

    for tname, ty in custom_data_models.items():
        fields = _extract_fields(ty)
        if not fields:
            continue

        # Generate example variable name (lowercase type name)
        var_name = tname.lower()
        if var_name == tname:  # Already lowercase, add prefix
            var_name = f"my_{var_name}"

        field_examples = []
        for fname, ftype in fields:
            origin = get_origin(ftype)
            args = get_args(ftype)

            # Basic field access
            access_expr = f"{var_name}.{fname}"

            # Determine type description and nested access
            if origin is list or (origin is not None and getattr(origin, '__name__', '') == 'List'):
                elem_type = args[0] if args else "element"
                elem_type_name = getattr(elem_type, '__name__', str(elem_type))
                type_desc = f"list[{elem_type_name}]"

                # Add examples for list operations
                field_examples.append(f"  - `{access_expr}` → {type_desc}")
                field_examples.append(f"  - `len({access_expr})` → list length")
                field_examples.append(f"  - `{access_expr}[0]` → first {elem_type_name}")

                # If element is a data model, show nested access
                if _is_data_model(elem_type):
                    nested_fields = _extract_fields(elem_type)
                    if nested_fields:
                        nf_name, _ = nested_fields[0]
                        field_examples.append(f"  - `{access_expr}[0].{nf_name}` → nested field")
            elif origin is dict:
                key_type = args[0] if args else "str"
                val_type = args[1] if len(args) > 1 else "any"
                type_desc = f"dict[{getattr(key_type, '__name__', str(key_type))}, {getattr(val_type, '__name__', str(val_type))}]"
                field_examples.append(f"  - `{access_expr}` → {type_desc}")
                field_examples.append(f"  - `{access_expr}['key']` → value at key")
                field_examples.append(f"  - `'key' in {access_expr}` → check key exists")
            elif _is_data_model(ftype):
                type_desc = ftype.__name__
                field_examples.append(f"  - `{access_expr}` → {type_desc}")
                # Show nested field access
                nested_fields = _extract_fields(ftype)
                if nested_fields:
                    nf_name, _ = nested_fields[0]
                    field_examples.append(f"  - `{access_expr}.{nf_name}` → nested field")
            else:
                type_desc = getattr(ftype, '__name__', str(ftype))
                field_examples.append(f"  - `{access_expr}` → {type_desc}")

        if field_examples:
            lines.append(f"**{tname}** (e.g., `{var_name}`):")
            lines.extend(field_examples)
            lines.append("")

    if not lines:
        return ""

    return "## Field Access Cheatsheet\n\n" + "\n".join(lines)



# ---------------------------------------------------------------------------
# Planner module
# ---------------------------------------------------------------------------

class Planner(dspy.Module):
    """DSPy module that generates a Soteria Plan from a task description.

    The LM is instructed with the Plan DSL format reference. Its output is:

      1. Parsed directly via :func:`parse_plans`.
      2. Compiled via :func:`compile_plans`.

    Parameters
    ----------
    tool_registry : ToolRegistry
        Registry containing tool definitions and typing context.
    plan_registry : PlanRegistry
        Registry containing sub-plan definitions.
    policy_desc : str | None
        Optional policy description for the planner.
    lm : Any
        Optional DSPy language model.
    """

    def __init__(self, tool_registry: ToolRegistry, plan_registry: PlanRegistry, policy_desc: str | None = None, lm=None) -> None:
        super().__init__()
        self.tool_registry = tool_registry
        self.plan_registry = plan_registry
        self._tool_defs: List[ToolDef] = tool_registry.tool_defs
        self._typing_ctx: dict[str, z3.SortRef] = tool_registry.nominal_ctx
        self._py_typing_ctx: dict[str, type] = tool_registry.nominal_pyty_ctx
        self._policy_desc = policy_desc or "No policy provided."

        custom_data_models = {}
        for ty in tool_registry.typing_ctx.keys():
            if _is_data_model(ty):
                tname = type_to_str(ty)
                custom_data_models[tname] = ty
        avail_types = "; ".join(ty for ty in self._typing_ctx.keys())
        avail_tools = _tool_defs_to_json(tool_registry.tool_defs)
        data_models = "\n".join(f"{tname}: {ty.model_json_schema()}" for tname, ty in custom_data_models.items())

        z3_types = {}
        for ty in self._typing_ctx.values():
            if hasattr(ty, soteria.SOTERIA_DT_TAG):
                z3_types[ty.name()] = [(ty.constructor(i).name(),
                                           [f"{ty.accessor(i, j)}"
                                                for j in range(ty.constructor(i).arity())])
                                        for i in range(ty.num_constructors())]
        # (name, docstring)
        plan_docs = []
        plan_examples = []
        for plan_name in self.plan_registry.plans():
            plan = self.plan_registry.get_plan(plan_name)
            if plan is not None:
                plan_docs.append(f"{plan_name}: {self.plan_registry.get_docstring(plan_name)}")
                dsl_src = self.plan_registry.get_dsl_source(plan_name)
                if dsl_src and len(plan_examples) < 3:
                    plan_examples.append((plan_name, dsl_src))

        self._predict = dspy.Predict(_PlanSignatureDSL, lm=lm)

        z3_types_str = "\n".join(f"  - {name}: {ctors}" for name, ctors in z3_types.items()) or "(none)"
        plan_docs_str = "\n".join(f"  - {doc}" for doc in plan_docs) or "(none)"
        field_access_cheatsheet = _generate_field_access_cheatsheet(custom_data_models)
        if plan_examples:
            examples_parts = []
            for name, src in plan_examples:
                examples_parts.append(f"### Example: {name}\n```\n{src.strip()}\n```")
            examples_section = (
                "## Verified Plan Examples\n\n"
                "These are verified sub-plans from this domain. Study them to understand "
                "the correct patterns, guard structure, and tool call conventions. "
                "Follow the same style.\n\n"
                + "\n\n".join(examples_parts)
            )
        else:
            examples_section = ""
        data_models_str = data_models or "(none)"

        self._base_instructions = f"""\
You are a plan generator. Given a task description, produce a plan as Python code following the syntax below exactly.

# Plan Syntax (Python)

{PLAN_DSL_FORMAT_PROMPT}

# Available Tools, Types, and Data Models

You must ONLY use the tools, types, and data models listed here. Do not invent new ones.

## Tools

Each tool has: name, description, parameters (with types), and an optional contract (result_type, pre/post conditions).

{avail_tools}

## Types

{avail_types}

## Custom Data Models

Format: <name>: <JSON schema>

{data_models_str}

{field_access_cheatsheet}

## Data Model Constructors

Use these constructor names with `Type.ctor(...)`:

{z3_types_str}

## Reusable Sub-plans

These pre-defined plans can be invoked via `invoke()`.
When verifier struggles to verify or you struggle to get a plan verified, consider invoking these sub-plans to accomplish common tasks.
You MUST use them as much as possible to avoid repetition:

{plan_docs_str}

{examples_section}

# Common Mistakes (Quick Reference)

{MISTAKES_SUMMARY_PROMPT}

# Planning Strategy

- Use lookup and search tools to resolve missing or ambiguous information.
  For example, if the user says "West Coast" instead of a specific airport,
  plan to search available options and filter, rather than giving up.
- Build multi-step plans: gather data first (search, get details), then act.
- `transfer_to_human_agents` is a LAST RESORT — only use it when the
  available tools genuinely cannot handle the request.  If any tool could
  make progress (search, list, get details), plan to use it instead.
- When information is incomplete, plan to obtain it from tool calls before
  concluding the task is impossible.

# Policy

You MUST follow this policy when writing the plan:

{self._policy_desc}

# Rules for Fixing Errors

When fixing a verifier error:
- The fixed plan MUST still follow the policy above.
- Do NOT repeat the same mistake.
- Do NOT drop any input values from the user prompt.
- All `accepting` states MUST complete every operation the user requested."""

        # Tier 1: Minimal instructions for first attempt (faster, smaller prompt)
        self._tier1_instructions = f"""\
You are a plan generator. Given a task description, produce a plan as Python code.

# Plan Syntax (Quick Reference)

{MINIMAL_SYNTAX_PROMPT}

# Available Tools

{avail_tools}

## Types

{avail_types}

## Custom Data Models

{data_models_str}

{examples_section}

# Policy

{self._policy_desc}"""

        # Track which tier to use (1 = minimal, 2+ = full)
        self._current_tier = 1

        self._predict.signature = self._predict.signature.with_instructions(self._base_instructions)
        self.prev_turns = dspy.History(messages=[])

    def set_task(self, task: str) -> None:
        """Set the task description in the system prompt.

        Call this once before the retry loop so the task is part of the
        system instructions rather than repeated in every user message.
        """
        # Detect task type and inject relevant guidance
        task_types = _detect_task_type(task)
        task_guidance = _get_task_guidance(task_types)
        if task_types:
            logger.debug(f"[Planner] Detected task types: {task_types}")

        # Try to match a template for this task
        template_prompt = get_template_for_task(task)
        if template_prompt:
            logger.info(f"[Planner] Matched template for task")
            self._matched_template = True
        else:
            template_prompt = ""
            self._matched_template = False

        # Tier 2/3: Full instructions with task
        self._task_instructions = (
            self._base_instructions
            + task_guidance
            + template_prompt
            + f"\n\n## Task\n{task}"
        )

        # Tier 1: Minimal instructions with task and template (for first attempt)
        self._tier1_task_instructions = (
            self._tier1_instructions
            + task_guidance
            + template_prompt  # Templates are especially useful in tier 1
            + f"\n\n## Task\n{task}"
        )

        # Reset tier for new task
        self._current_tier = 1

        # Start with tier 1 (minimal) instructions
        self._predict.signature = self._predict.signature.with_instructions(
            self._tier1_task_instructions
        )
        tier_info = "tier 1 (minimal)"
        if self._matched_template:
            tier_info += " + template"
        logger.info(f"[Planner] Using {tier_info} prompt for first attempt")

    def _escalate_tier(self, error_type: str) -> None:
        """Escalate to higher tier based on error type.

        Tier 1: Minimal syntax (first attempt)
        Tier 2: Full syntax (parse/compile errors)
        Tier 3: Full syntax + detailed guidance (verification errors)
        """
        if self._current_tier >= 2:
            return  # Already at full tier

        self._current_tier = 2
        logger.info(f"[Planner] Escalating to tier 2 (full) prompt due to {error_type}")

        # Switch to full instructions
        self._predict.signature = self._predict.signature.with_instructions(
            self._task_instructions
        )

    def _retry_instructions(self) -> str:
        """Build focused system instructions for a retry attempt.

        Adds a short preamble directing the model to prioritize the error
        (passed separately via the ``verifier_msg`` input field) over the
        reference material.  Does NOT duplicate the error itself — it
        appears exactly once, in the input field.

        Uses a slimmed-down syntax reference (examples stripped) to save tokens.
        """
        # Use tier-1 (minimal) instructions as the base for retries to keep
        # the prompt small enough for models with limited context windows
        # (e.g. Snowflake Cortex), while still providing the task and policy.
        base = getattr(self, "_tier1_task_instructions",
                       getattr(self, "_task_instructions", self._base_instructions))
        return (
            "## YOUR ONLY JOB RIGHT NOW: FIX EVERY ERROR DESCRIBED BELOW\n\n"
            "The error message in the input describes exactly what went wrong.\n"
            "Read it carefully. Apply the minimal fix needed — but if the error lists "
            "**multiple issues** (look for a header like `Parse error: N issues found` "
            "followed by an enumerated list), you MUST repair **every listed site in "
            "this retry**, not just the first one. Each entry names its state and line "
            "number; visit every one.\n\n"
            "**Common fix patterns:**\n"
            "- **'call not allowed inside invoke'** → Move `call()` to a SEPARATE `@state` function\n"
            "- 'Precondition violation' with counterexample `x=\"\"` → Add `x != ''` to `llm_eval ensures`\n"
            "- 'Path condition infeasible' / 'unreachable state' → Remove the redundant `else` branch; the llm_eval ensures already prevents that case\n"
            "- 'Sub-plan not in uses' → Add the sub-plan name to `uses()`\n"
            "- 'only halting states' → Add a path to an `accepting()` state for achievable tasks\n\n"
            "**Do NOT:**\n"
            "- Restructure the entire plan\n"
            "- Add defensive guards for conditions already guaranteed by ensures\n"
            "- Fix only some of the enumerated issues and leave the rest for later\n"
            "- Return an empty plan — always output a complete plan\n"
            "---\n\n"
        ) + base

    def _call_lm_directly(self, predict, verifier_msg: str) -> str | None:
        """Call the LM directly (bypassing DSPy adapter) to recover plan text.

        Used as a fallback when DSPy's JSONAdapter fails to parse the model
        response (e.g. model returns bare `{}` or plain text without field headers).
        """
        try:
            lm = predict.lm or dspy.settings.lm
            # Build a minimal messages list from the predict signature
            system_msg = predict.signature.instructions or ""
            task_field = predict.signature.fields.get("task") or ""
            user_content = (
                f"{system_msg}\n\n"
                f"Generate a Soteria plan as a Python def main(): function.\n"
                f"Return ONLY the Python code, no JSON wrapper.\n"
            )
            if verifier_msg:
                user_content += f"\n\nPrevious error to fix:\n{verifier_msg}"
            messages = [{"role": "user", "content": user_content}]
            result = lm(messages=messages)
            if result and isinstance(result, list):
                return result[0] or None
            return None
        except Exception as e:
            logger.warning(f"[Planner] Direct LM fallback also failed: {e}")
            return None

    def forward(
        self,
        verifier_msg: str
    ) -> PlannerResult:
        """Generate a plan for the current task.

        Parameters
        ----------
        verifier_msg : str
            Error feedback from the verifier on the previous attempt.
            Empty string on the first attempt.

        Returns
        -------
        PlannerResult
        """
        logger.info(f"[Planner] Generating plan (tier {self._current_tier})")
        self.plan_registry.reset()

        # On retries, escalate to full prompt and inject error guidance
        if verifier_msg:
            # Determine error type for tier escalation
            error_type = "unknown"
            if "Parse error" in verifier_msg or "SyntaxError" in verifier_msg:
                error_type = "parse"
            elif "Expression error" in verifier_msg or "compile" in verifier_msg.lower():
                error_type = "compile"
            elif "verification" in verifier_msg.lower() or "Precondition" in verifier_msg:
                error_type = "verification"

            # Escalate to full prompt on any error
            self._escalate_tier(error_type)

            predict = self._predict.deepcopy()
            predict.signature = predict.signature.with_instructions(
                self._retry_instructions()
            )
        else:
            predict = self._predict

        try:
            pred = predict(
                verifier_msg=verifier_msg,
                history=self.prev_turns,
            )
        except Exception as _adapter_exc:
            # DSPy's JSONAdapter raises AdapterParseError when the model returns
            # something it can't parse (e.g. `{}`, `{namespace}`, plain text).
            # Fall back: call the LM directly and treat the raw response as plan_dsl.
            _exc_type = type(_adapter_exc).__name__
            if "AdapterParseError" in _exc_type or "JSONAdapter" in str(_adapter_exc) or "Adapter" in _exc_type:
                logger.warning(f"[Planner] DSPy adapter parse failed ({_adapter_exc}); attempting direct LM fallback")
                _raw_plan = self._call_lm_directly(predict, verifier_msg)
                if _raw_plan:
                    # Wrap as a minimal prediction object so _process_dsl_output can handle it
                    class _FakePred:
                        plan_dsl = _raw_plan
                        response = _raw_plan
                    pred = _FakePred()
                else:
                    raise
            else:
                raise

        # If DSPy's adapter failed to populate plan_dsl/response (e.g. model returned
        # bare {} or a plain-text plan without DSPy field headers), try to recover by
        # reading the raw LM response from SnowflakeLM-style history ("response" key).
        if not (pred.plan_dsl or "").strip() and not (pred.response or "").strip():
            try:
                lm = predict.lm or dspy.settings.lm
                if hasattr(lm, 'history') and lm.history:
                    raw = lm.history[-1].get("response", "")
                    if raw and raw.strip() not in ("{}", ""):
                        # Inject into pred so _process_dsl_output's extraction handles it
                        try:
                            pred.response = raw
                        except Exception:
                            class _FakePred:  # noqa: F811
                                plan_dsl = ""
                                response = raw
                            pred = _FakePred()
            except Exception:
                pass

        # Log raw LM output for diagnostics — helps identify DSPy field
        # extraction failures vs model genuinely returning nothing.
        try:
            lm = predict.lm or dspy.settings.lm
            if hasattr(lm, 'history') and lm.history:
                last_entry = lm.history[-1]
                # SnowflakeLM stores "response" key; dspy.LM stores "outputs"
                raw_outputs = last_entry.get("outputs", [])
                raw_response = last_entry.get("response", "")
                if raw_outputs:
                    raw_text = raw_outputs[-1] if isinstance(raw_outputs[-1], str) else raw_outputs[-1].get("text", "")
                    logger.debug(f"[Planner] Raw LM output ({len(raw_text)} chars): {raw_text[:500]}")
                elif raw_response:
                    logger.debug(f"[Planner] Raw LM response ({len(raw_response)} chars): {raw_response[:500]}")
                else:
                    logger.warning("[Planner] LM history entry has no outputs")
        except Exception:
            pass  # Don't let diagnostics crash the planner
        # Store a history entry on retries so the model can see what it tried
        # and what went wrong.  Keys MUST match the signature fields so DSPy's
        # ChatAdapter produces non-empty user/assistant turns:
        #   user turn  → input fields (verifier_msg)
        #   assistant  → output fields (plan_dsl, response)
        if verifier_msg:
            # Truncate the error to a short summary — the full error is in
            # the verifier_msg input field, not in history.
            error_summary = verifier_msg[:300] + ("..." if len(verifier_msg) > 300 else "")
            # Cap the response too — storing a 10K+ plan in history pushes
            # the total prompt over the context limit for models like Snowflake
            # Cortex.  A short excerpt is enough context for the next attempt.
            _MAX_RESPONSE_HISTORY = 500
            response_excerpt = (pred.response or "")[:_MAX_RESPONSE_HISTORY]
            if len(pred.response or "") > _MAX_RESPONSE_HISTORY:
                response_excerpt += "...(truncated)"
            self.prev_turns.messages.append({
                "verifier_msg": error_summary,   # match input field name
                "plan_dsl": (pred.plan_dsl or "").strip()[:500],  # match output field
                "response": response_excerpt,
            })
            # Cap history to prevent quadratic context growth.
            # Use in-place deletion since dspy.History is a frozen Pydantic model
            # (attribute reassignment raises ValidationError).
            while len(self.prev_turns.messages) > _MAX_HISTORY_ENTRIES:
                del self.prev_turns.messages[0]

        logger.info(f"[Planner] {pred.response}")

        return self._process_dsl_output(pred)

    def _process_dsl_output(self, pred) -> PlannerResult:
        """Process plan Python code output from the LM."""
        raw_dsl = (pred.plan_dsl or "").strip()

        # Fallback: if plan_dsl is empty, try to extract plan code from
        # the response field. This handles models/endpoints where DSPy's
        # field-header extraction ([[ ## plan_dsl ## ]]) fails — the model
        # may put everything in the response field instead.
        if not raw_dsl:
            response_text = pred.response or ""
            extracted = _extract_code_from_text(response_text)
            if extracted:
                logger.warning(
                    "[Planner] plan_dsl was empty; extracted plan code from response field"
                )
                raw_dsl = extracted

        if not raw_dsl:
            logger.error(
                "[Planner] Empty plan_dsl from LLM. response field: %s",
                (pred.response or "")[:500],
            )
            return PlannerResult(
                plan=None, plan_def=None, plan_str=None,
                error="Model returned empty plan_dsl. Check model compatibility with DSPy output format.",
            )

        # Strip markdown fences the LLM may wrap around the code
        if raw_dsl.startswith("```"):
            raw_dsl = raw_dsl.split("\n", 1)[-1]
            raw_dsl = raw_dsl.rsplit("```", 1)[0].strip()

        logger.info(f"[Planner] Raw plan:\n{raw_dsl}")

        # Step 1: Apply deterministic auto-fixes before parsing
        from soteria.utils.static_validation import auto_fix_source
        fixed_dsl, applied_fixes = auto_fix_source(raw_dsl)
        if applied_fixes:
            logger.debug(f"[StaticFix] Auto-applied {len(applied_fixes)} fix(es): {applied_fixes}")
        raw_dsl = fixed_dsl

        # Step 1b: Parse Python plan code → dict[str, PlanDef]
        try:
            plan_defs = parse_plans_py(raw_dsl)
        except (SyntaxError, KeyError, TypeError, ValueError) as exc:
            return PlannerResult(
                plan=None, plan_def=None, plan_str=raw_dsl,
                error=_format_parse_error(exc),
            )

        # Step 2: Pre-validate expression strings before compilation
        from soteria.utils.compile import validate_plan_expressions
        from soteria.utils.static_validation import StaticValidationPass
        expr_errors: list[str] = []
        for pdef in plan_defs.values():
            expr_errors.extend(validate_plan_expressions(pdef, self.tool_registry, self.plan_registry))
        if expr_errors:
            error_msg = (
                "Expression errors in plan:\n"
                + "\n".join(f"  - {e}" for e in expr_errors)
                + "\n\n**Fix only the specific expressions listed above.** Do not rewrite the entire plan."
            )
            return PlannerResult(
                plan=None, plan_def=plan_defs, plan_str=raw_dsl,
                error=error_msg,
            )

        # Step 2b: Static validation pass — deterministic structural checks
        static_issues = StaticValidationPass().validate(plan_defs, tool_registry=self.tool_registry)
        if static_issues:
            error_msg = (
                "Static validation errors in plan (fix ALL of the following):\n"
                + "\n\n".join(f"[Issue {i+1}]\n{e}" for i, e in enumerate(static_issues))
            )
            return PlannerResult(
                plan=None, plan_def=plan_defs, plan_str=raw_dsl,
                error=error_msg,
            )

        # Step 3: Compile
        try:
            plans = compile_plans(plan_defs, self.tool_registry, self.plan_registry)
            available_actions = {t.name for t in self.tool_registry.defs.values()}
            for p in plans:
                plans[p].actions = available_actions | {
                    t.action for t in plans[p].transitions if t.is_sub_plan
                }
        except SyntaxError as exc:
            return PlannerResult(
                plan=None, plan_def=plan_defs, plan_str=raw_dsl,
                error=_format_compile_error(exc, category="Expression syntax error"),
            )
        except (TypeError, ValueError) as exc:
            return PlannerResult(
                plan=None, plan_def=plan_defs, plan_str=raw_dsl,
                error=_format_compile_error(exc, category="Plan compilation error"),
            )
        except Exception as exc:
            return PlannerResult(
                plan=None, plan_def=plan_defs, plan_str=raw_dsl,
                error=_format_compile_error(exc, category="Unexpected build error"),
            )

        return PlannerResult(plan=plans, plan_def=plan_defs, plan_str=raw_dsl, error=None)
