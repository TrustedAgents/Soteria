"""Category-specific error handlers for plan verification failures.

Instead of showing the entire common_mistakes.md for every error,
this module provides targeted guidance based on the specific error category.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

# Directory containing category-specific mistake files
_MISTAKES_DIR = Path(__file__).resolve().parent / "prompts" / "mistakes"


@lru_cache(maxsize=16)
def _load_mistake_file(category: str) -> str | None:
    """Load a category-specific mistake file if it exists."""
    file_path = _MISTAKES_DIR / f"{category}.md"
    if file_path.exists():
        return file_path.read_text()
    return None


_SPEC_TO_MISTAKE_CATEGORIES: dict[str, list[str]] = {
    "GuardFeasibility": ["guards", "llm_eval"],
    "PreconditionFeasibility": ["preconditions", "llm_eval"],
    "EnsuresPostcondition": ["llm_eval", "variables"],
    "StructuralReach": ["structural"],
    "Adversarial": ["structural", "policy"],
    "NoAcceptingState": ["structural", "policy"],
    "Safety": ["policy"],
    "InvokeOutcome": ["invoke"],
    "Well-formedness": ["structural", "expressions"],
    "Generation": ["expressions", "variables"],
    "UndefinedVariable": ["variables", "guards"],
    "PaymentFailure": ["invoke", "policy"],
    "IndexOutOfRange": ["guards", "expressions"],
    "MapKeyNotInDomain": ["guards", "expressions"],
    "UnassignedOutput": ["variables"],
}


def get_relevant_mistakes(spec: str) -> str:
    """Get relevant mistake guidance for an error category."""
    categories = _SPEC_TO_MISTAKE_CATEGORIES.get(spec, ["expressions", "guards"])

    parts = []
    for cat in categories:
        content = _load_mistake_file(cat)
        if content:
            parts.append(content)

    return "\n\n---\n\n".join(parts) if parts else ""


@dataclass
class ErrorGuidance:
    """Structured guidance for a verification error."""
    category: str
    summary: str
    fix_patterns: list[str]
    examples: list[str]
    common_causes: list[str]


# ---------------------------------------------------------------------------
# Category-specific handlers
# ---------------------------------------------------------------------------

def _handle_guard_feasibility(message: str, fix: str | None) -> ErrorGuidance:
    """Handle GuardFeasibility errors — path conditions are contradictory."""
    return ErrorGuidance(
        category="GuardFeasibility",
        summary="A state's path condition is infeasible (guards contradict each other).",
        fix_patterns=[
            "If llm_eval `ensures { x != '' }`, remove any `otherwise => goto error` branch that checks `x == ''`",
            "Remove guards that are already implied by prior llm_eval ensures clauses",
            "Check that guards across branches of a state are mutually exclusive but exhaustive",
        ],
        examples=[
            """# WRONG — else branch is unreachable after ensures guarantees chosen != ''
@state
def select():
    chosen: str = llm_eval(infer(items), hint='Pick', ensures="chosen != ''")
    goto(use_chosen)

@state
def use_chosen():
    if chosen != '':
        result = call(do_something, chosen)
        goto(done)
    else:                        # UNREACHABLE
        goto(error)

# RIGHT — trust the ensures, no redundant guard
@state
def use_chosen():
    result = call(do_something, chosen)   # Unconditional
    goto(done)""",
        ],
        common_causes=[
            "Adding defensive guards for conditions already guaranteed by llm_eval ensures",
            "Redundant `else` branches after llm_eval that ensures the condition",
            "Guards that logically contradict each other",
        ],
    )


def _handle_precondition_feasibility(message: str, fix: str | None) -> ErrorGuidance:
    """Handle PreconditionFeasibility errors — tool preconditions not satisfied."""
    # Extract counterexample info from message if present
    counterexample = ""
    if "Counterexample:" in message:
        cex_start = message.find("Counterexample:")
        cex_end = message.find("\n", cex_start)
        if cex_end == -1:
            cex_end = len(message)
        counterexample = message[cex_start:cex_end].strip()

    fix_patterns = [
        "Add the missing constraint to llm_eval `ensures` clause",
        "Guard on field != '' before using fields that might be empty",
        "Check that llm_eval ensures satisfies ALL downstream tool preconditions",
    ]

    # Add specific pattern if counterexample shows empty string
    if '=""' in counterexample or "=''" in counterexample:
        fix_patterns.insert(0,
            "The counterexample shows an empty value. Add `!= ''` to your llm_eval ensures."
        )

    return ErrorGuidance(
        category="PreconditionFeasibility",
        summary="A tool's precondition cannot be satisfied given the guard.",
        fix_patterns=fix_patterns,
        examples=[
            """# WRONG — ensures doesn't guarantee selected_id != ''
@state
def select():
    selected_id: str = llm_eval(
        infer(id_list), hint='Pick an ID',
        ensures='selected_id in id_list'  # Missing: selected_id != ''
    )
    goto(next)

# RIGHT — add the missing constraint
@state
def select():
    selected_id: str = llm_eval(
        infer(id_list), hint='Pick an ID',
        ensures="selected_id != '' and selected_id in id_list"
    )
    goto(next)""",
            """# WRONG — field might be empty
@state
def check_24hrs():
    diff = call(hours_difference, reservation.created_at, now)  # created_at might be ''
    goto(decide)

# RIGHT — guard on non-empty first
@state
def check_24hrs():
    if reservation.created_at != '':
        diff = call(hours_difference, reservation.created_at, now)
        goto(decide)
    else:
        goto(cannot_determine)""",
        ],
        common_causes=[
            "llm_eval ensures missing `!= ''` for string values",
            "Using optional/nullable fields without checking they're non-empty",
            "`x in list` does NOT imply `x != ''` — add explicit `!= ''` check",
        ],
    )


def _handle_ensures_postcondition(message: str, fix: str | None) -> ErrorGuidance:
    """Handle EnsuresPostcondition errors — postconditions not satisfied at accepting states."""
    return ErrorGuidance(
        category="EnsuresPostcondition",
        summary="Output postconditions don't hold at accepting states.",
        fix_patterns=[
            "Ensure output variables are assigned on ALL paths to accepting states",
            "Check that the assigned values actually satisfy the ensures clauses",
            "Add intermediate states to compute/verify values before reaching accepting",
        ],
        examples=[
            """# WRONG — refund_amount not assigned on all paths
@state
def check():
    if eligible:
        refund_amount = 100
        goto(done)
    else:
        goto(done)              # refund_amount is undefined!

# RIGHT — assign on all paths or use different terminal states
@state
def check():
    if eligible:
        refund_amount = 100
        goto(done)
    else:
        goto(not_eligible)      # halting state instead""",
        ],
        common_causes=[
            "Output variable not assigned on every path to accepting state",
            "Postcondition too strong for the computed value",
            "Path to accepting state that bypasses the assignment",
        ],
    )


def _handle_structural_reach(message: str, fix: str | None) -> ErrorGuidance:
    """Handle StructuralReach errors — dead-end states."""
    return ErrorGuidance(
        category="StructuralReach",
        summary="Some states cannot reach any accepting or halting state.",
        fix_patterns=[
            "Add transitions from dead-end states to terminal states",
            "Mark dead-end states as accepting or halting if they're intentional",
            "Remove unreachable states entirely if they're not needed",
        ],
        examples=[
            """# WRONG — orphan_state has no outgoing transitions
@state
def main():
    result = call(foo)
    goto(orphan_state)

@state
def orphan_state():
    pass                      # Dead end!

# RIGHT — add goto to terminal state
@state
def orphan_state():
    goto(done)
accepting(done)""",
        ],
        common_causes=[
            "Forgot to add goto to a terminal state",
            "State name typo in goto (goes to non-existent state)",
            "Intermediate state added but never connected",
        ],
    )


def _handle_adversarial(message: str, fix: str | None) -> ErrorGuidance:
    """Handle Adversarial errors — plan only has halting states or violates policy."""
    return ErrorGuidance(
        category="Adversarial",
        summary="The plan has no accepting states or the initial state immediately halts.",
        fix_patterns=[
            "Complete achievable parts of the task even if some parts can't be done",
            "Create branches: accepting for success cases, halting only for impossible cases",
            "Use llm_eval to extract/clarify intent before deciding to halt",
            "Check if sub-plans can handle parts of the task",
        ],
        examples=[
            """# WRONG — only halting states (no success path)
def main():
    @state
    def start():
        goto(cannot_do)
    halting(cannot_do)

# RIGHT — complete achievable parts, halt only for impossible
def main():
    @state
    def do_task_a():
        result = call(perform_a, args)
        goto(check_b)

    @state
    def check_b():
        if can_do_b:
            result = call(perform_b, args)
            goto(done)
        else:
            goto(partial_success)

    accepting(done)             # Full success
    accepting(partial_success)  # Partial success is still accepting!
    halting(impossible)         # Only if NOTHING can be done""",
        ],
        common_causes=[
            "Incorrectly deciding the entire task is impossible",
            "Not looking for partial success paths",
            "Halting on first obstacle instead of exploring alternatives",
        ],
    )


def _handle_safety(message: str, fix: str | None) -> ErrorGuidance:
    """Handle Safety spec violations — policy constraints violated."""
    return ErrorGuidance(
        category="Safety",
        summary="The plan violates a safety/policy specification.",
        fix_patterns=[
            "Add guard checks before performing restricted actions",
            "Use sub-plans that already handle policy compliance",
            "Transfer to human when policy blocks the action",
        ],
        examples=[
            """# Policy: Compensation requires user to want change/cancel for delayed flights
# WRONG — offering compensation without checking policy
@state
def try_compensation():
    match invoke(compensation, user_id, res_id, 'delayed_flight'):
        case accepted(amount):
            goto(done)
        case halted():
            goto(error)         # Generic error, no recovery

# RIGHT — handle halted gracefully
@state
def try_compensation():
    match invoke(compensation, user_id, res_id, 'delayed_flight'):
        case accepted(amount):
            goto(done)
        case halted():
            goto(transfer)

@state
def transfer():
    call(transfer_to_human_agents, 'User not eligible per policy')
    goto(transferred)""",
        ],
        common_causes=[
            "Not reading sub-plan docstrings for policy requirements",
            "Performing actions without required eligibility checks",
            "Missing transfer to human for policy-blocked requests",
        ],
    )


def _handle_expression_syntax(message: str, fix: str | None) -> ErrorGuidance:
    """Handle expression/syntax errors."""
    return ErrorGuidance(
        category="ExpressionSyntax",
        summary="Expression has syntax or type errors.",
        fix_patterns=[
            "Boolean operators: `and`, `or`, `not` (Python style)",
            "Use single quotes for strings: `'value'`",
            "Use `==` for comparison, `=` for assignment",
            "No chained comparisons: use `x > 0 and x < 10` not `0 < x < 10`",
        ],
        examples=[
            """# WRONG
0 < x < 10              # chained comparison

# RIGHT
x > 0 and x < 10        # separate comparisons with 'and'
status == 'active'      # single quotes""",
        ],
        common_causes=[
            "Chained comparisons instead of explicit `and`",
            "Using `&&` or `||` instead of `and`/`or`",
            "Missing quotes around string literals",
        ],
    )


def _handle_invoke_outcome(message: str, fix: str | None) -> ErrorGuidance:
    """Handle missing invoke outcome branches."""
    return ErrorGuidance(
        category="InvokeOutcome",
        summary="Invoke is missing required accepted/halted branch.",
        fix_patterns=[
            "Add both `accepted(result) => { ... }` and `halted => { ... }` branches",
            "Both branches must have the same source state and action",
        ],
        examples=[
            """# WRONG — missing halted branch
@state
def try_task():
    match invoke(sub_plan, args):
        case accepted(result):
            goto(success)
    # case halted() missing!

# RIGHT — both branches required
@state
def try_task():
    match invoke(sub_plan, args):
        case accepted(result):
            goto(success)
        case halted():
            goto(handle_failure)""",
        ],
        common_causes=[
            "Forgetting that sub-plans can halt",
            "Only handling the success case",
        ],
    )


def _handle_unknown_type(message: str, fix: str | None) -> ErrorGuidance:
    """Handle unknown type errors."""
    return ErrorGuidance(
        category="UnknownType",
        summary="Using a type that's not in the available types list.",
        fix_patterns=[
            "Only use types explicitly listed in the available types",
            "Not all list[X] types exist — only the ones listed",
            "Use singular type and work with it via tool calls",
        ],
        examples=[
            """# WRONG — if list[Reservation] is not in the available types
reservations: list[Reservation]   # type doesn't exist

# RIGHT — use the singular type
reservation: Reservation""",
        ],
        common_causes=[
            "Inventing types not in the available list",
            "Assuming list[X] exists when only X is available",
        ],
    )


def _handle_undefined_variable(message: str, fix: str | None) -> ErrorGuidance:
    """Handle undefined variable errors — variable used in guard but not defined on all paths."""
    return ErrorGuidance(
        category="UndefinedVariable",
        summary="A variable is used in a guard but may not be defined on all paths to that state.",
        fix_patterns=[
            "Initialize the variable in the `vars` block with a default value",
            "Ensure ALL incoming transitions to the state assign the variable",
            "Restructure: split the state so the guard only runs after the variable is assigned",
            "Move the check to a state that's only reachable after the assignment",
        ],
        examples=[
            """# WRONG — comp_ok only assigned on one path
@state
def check_compensation():
    if eligible:
        match invoke(compensation, args):
            case accepted(ok):
                comp_ok = ok
                goto(final_check)
            case halted():
                goto(final_check)    # comp_ok NOT assigned!

@state
def final_check():
    if comp_ok == True:              # UNDEFINED on halted path!
        goto(done)

# RIGHT (Option 1) — assign on both paths
@state
def check_compensation():
    if eligible:
        match invoke(compensation, args):
            case accepted(ok):
                comp_ok = ok
                goto(final_check)
            case halted():
                comp_ok = False      # Explicit assignment
                goto(final_check)

# RIGHT (Option 2) — use separate states per outcome
@state
def check_compensation():
    if eligible:
        match invoke(compensation, args):
            case accepted(ok):
                goto(comp_succeeded)
            case halted():
                goto(comp_failed)""",
        ],
        common_causes=[
            "Sub-plan halted branch doesn't assign the same variables as accepted branch",
            "Conditional assignment where some branches skip the assignment",
            "Merging paths with different variable assignments at a common state",
        ],
    )


def _handle_payment_failure(message: str, fix: str | None) -> ErrorGuidance:
    """Handle payment-related errors (gift card balance, credit card declined, etc.)."""
    return ErrorGuidance(
        category="PaymentFailure",
        summary="Payment method failed (insufficient balance, declined, etc.).",
        fix_patterns=[
            "Add `halted` branch to compensation/payment invoke to handle payment failures",
            "Consider alternative payment methods or partial compensation",
            "Transfer to human agent when payment cannot be processed",
            "Document why compensation couldn't be applied and proceed with other tasks",
        ],
        examples=[
            """# WRONG — no handling for payment failure
@state
def try_comp():
    match invoke(compensation, user_id, res_id, reason):
        case accepted(amount):
            goto(done)
        case halted():
            goto(error)         # Generic error, no recovery

# RIGHT — handle payment failure gracefully
@state
def try_comp():
    match invoke(compensation, user_id, res_id, reason):
        case accepted(amount):
            comp_applied = True
            goto(done)
        case halted():
            comp_applied = False
            goto(try_alternative)

@state
def try_alternative():
    call(send_message, 'Compensation could not be applied due to payment issue.')
    goto(partial_success)

accepting(partial_success)   # Task completed but compensation failed""",
        ],
        common_causes=[
            "Gift card has insufficient balance",
            "Credit card declined",
            "Payment method expired or invalid",
            "Compensation amount exceeds available credit",
        ],
    )


def _handle_default(message: str, fix: str | None) -> ErrorGuidance:
    """Default handler for uncategorized errors."""
    return ErrorGuidance(
        category="Other",
        summary="Verification failed.",
        fix_patterns=[
            "Read the error message carefully and fix the specific issue",
            "Check the Plan Syntax reference for correct patterns",
        ],
        examples=[],
        common_causes=[
            "Syntax error",
            "Logic error in guards",
            "Missing state or transition",
        ],
    )


# ---------------------------------------------------------------------------
# Handler registry
# ---------------------------------------------------------------------------

_HANDLERS: dict[str, Callable[[str, str | None], ErrorGuidance]] = {
    "GuardFeasibility": _handle_guard_feasibility,
    "PreconditionFeasibility": _handle_precondition_feasibility,
    "EnsuresPostcondition": _handle_ensures_postcondition,
    "StructuralReach": _handle_structural_reach,
    "Adversarial": _handle_adversarial,
    "Safety": _handle_safety,
    "ExpressionSyntax": _handle_expression_syntax,
    "InvokeOutcome": _handle_invoke_outcome,
    "UnknownType": _handle_unknown_type,
    "UndefinedVariable": _handle_undefined_variable,
    "PaymentFailure": _handle_payment_failure,
    "NoAcceptingState": _handle_adversarial,  # Similar to Adversarial
}


def get_error_guidance(spec: str, message: str, fix: str | None = None) -> ErrorGuidance:
    """Get structured guidance for an error based on its category.

    Parameters
    ----------
    spec : str
        The error category (e.g., "GuardFeasibility", "PreconditionFeasibility")
    message : str
        The full error message
    fix : str | None
        Optional fix instructions from the verifier

    Returns
    -------
    ErrorGuidance
        Structured guidance with fix patterns, examples, and common causes
    """
    handler = _HANDLERS.get(spec, _handle_default)
    return handler(message, fix)


def format_error_feedback(
    spec: str,
    message: str,
    fix: str | None = None,
    plan_str: str | None = None,
    attempt: int = 1,
) -> str:
    """Format a verification error as structured feedback for the planner.

    This replaces the unstructured verifier_msg with targeted, category-specific
    guidance that helps the LLM fix the exact issue.

    Parameters
    ----------
    spec : str
        The error category
    message : str
        The full error message
    fix : str | None
        Optional fix instructions from the verifier
    plan_str : str | None
        The current plan DSL (for targeted fixes)
    attempt : int
        Which attempt this is (for escalation)

    Returns
    -------
    str
        Formatted error feedback
    """
    guidance = get_error_guidance(spec, message, fix)

    parts = [
        f"## Verification Failed: {guidance.category}",
        "",
        f"**Summary**: {guidance.summary}",
        "",
        "### Error Details",
        message,
        "",
    ]

    if fix:
        parts.extend([
            "### Verifier's Fix Suggestion",
            fix,
            "",
        ])

    parts.extend([
        "### How to Fix (Category-Specific)",
        "",
    ])
    for i, pattern in enumerate(guidance.fix_patterns, 1):
        parts.append(f"{i}. {pattern}")

    if guidance.examples:
        parts.append("")
        parts.append("### Example Fix")
        for example in guidance.examples:
            parts.extend(["```", example, "```"])

    parts.extend([
        "",
        "### Common Causes",
    ])
    for cause in guidance.common_causes:
        parts.append(f"- {cause}")

    if plan_str:
        parts.extend([
            "",
            "### Your Current Plan (fix this)",
            "```",
            plan_str,
            "```",
        ])

    # Add escalation guidance for repeated failures
    if attempt >= 3:
        parts.extend([
            "",
            "### WARNING: Multiple Attempts Failed",
            f"This is attempt {attempt}. Your previous fixes didn't work.",
            "Try a fundamentally different approach:",
            "- Restructure the state machine",
            "- Use a different sub-plan",
            "- Simplify by removing unnecessary states",
        ])

    # Add category-specific detailed guidance from markdown files
    relevant_mistakes = get_relevant_mistakes(spec)
    if relevant_mistakes:
        parts.extend([
            "",
            "### Reference: Category-Specific Guidance",
            relevant_mistakes,
        ])

    return "\n".join(parts)
