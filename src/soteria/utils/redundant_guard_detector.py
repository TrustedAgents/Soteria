"""Redundant guard detection for plans with llm_eval ensures clauses.

When an llm_eval ensures clause guarantees a condition (e.g., `x != ''`),
having a guard that tests the negation (e.g., `x == ''`) creates an
unreachable state. This module detects such redundant guards and provides
actionable warnings before verification fails.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
import re

if TYPE_CHECKING:
    from soteria.utils.schemas import PlanDef, TransitionDef, LLMEvalDef


@dataclass
class RedundantGuardWarning:
    """A warning about a guard that is made impossible by a prior ensures."""

    llm_eval_state: str  # State where llm_eval is defined
    ensures_clause: str  # The ensures expression
    guard_state: str  # State where the redundant guard is
    guard_expr: str  # The guard expression
    reason: str  # Why the guard is redundant

    def to_message(self) -> str:
        """Generate a warning message."""
        return (
            f"Guard `{self.guard_expr}` at state '{self.guard_state}' is made "
            f"unreachable by the llm_eval ensures at state '{self.llm_eval_state}'.\n"
            f"  Ensures clause: `{self.ensures_clause}`\n"
            f"  {self.reason}\n"
            f"**Fix:** Remove the guard branch `{self.guard_expr} => {{ ... }}` "
            f"and any associated halting/error states that are now unreachable."
        )


def detect_redundant_guards(plan_def: "PlanDef") -> list[RedundantGuardWarning]:
    """Detect guards that are made unreachable by prior llm_eval ensures.

    This is a heuristic analysis that catches common patterns:
    - ensures `x != ''` followed by guard `x == ''`
    - ensures `seq_contains(list, x)` followed by guard `NOT seq_contains(...)`

    For full precision, use Z3 verification (progress.py).
    """
    warnings: list[RedundantGuardWarning] = []

    # Step 1: Collect llm_eval ensures clauses and their output variables
    llm_eval_info: dict[tuple[str, str], tuple[str, list[str], "LLMEvalDef"]] = {}
    # Maps (src_state, dst_state) -> (src_state, output_vars, llm_eval_def)

    for tdef in plan_def.transitions:
        if tdef.llm_eval_def is not None:
            output_vars = [o.name for o in tdef.llm_eval_def.outputs]
            llm_eval_info[(tdef.src, tdef.dst)] = (tdef.src, output_vars, tdef.llm_eval_def)

    if not llm_eval_info:
        return warnings

    # Step 2: Build reachability from each llm_eval destination
    reachable_from: dict[str, set[str]] = {}
    for (_src, dst_state) in llm_eval_info:
        if dst_state not in reachable_from:
            reachable_from[dst_state] = _compute_reachable(dst_state, plan_def)

    # Step 3: Check guards at reachable states for contradictions
    for (_src_key, llm_dst), (llm_src, output_vars, llm_def) in llm_eval_info.items():
        ensures = llm_def.ensures or ""
        if not ensures:
            continue

        reachable = reachable_from.get(llm_dst, set())
        reachable.add(llm_dst)

        for state in reachable:
            for tdef in plan_def.transitions:
                if tdef.src != state or not tdef.guard:
                    continue
                if tdef.guard == "otherwise":
                    continue

                # Check for common contradiction patterns
                warning = _check_contradiction(
                    llm_src, ensures, output_vars, state, tdef.guard
                )
                if warning:
                    warnings.append(warning)

    return warnings


def _compute_reachable(start: str, plan_def: "PlanDef") -> set[str]:
    """Compute all states reachable from a given state."""
    reachable = set()
    queue = [start]
    while queue:
        state = queue.pop(0)
        if state in reachable:
            continue
        reachable.add(state)
        for tdef in plan_def.transitions:
            if tdef.src == state and tdef.dst not in reachable:
                queue.append(tdef.dst)
    return reachable


def _check_contradiction(
    llm_src: str,
    ensures: str,
    output_vars: list[str],
    guard_state: str,
    guard: str,
) -> RedundantGuardWarning | None:
    """Check if a guard is contradicted by an ensures clause.

    Returns a warning if a contradiction is detected, None otherwise.
    This uses pattern matching for common cases.
    """
    # Normalize whitespace
    ensures_norm = " ".join(ensures.split())
    guard_norm = " ".join(guard.split())

    # Pattern 1: ensures `x != ''` vs guard `x == ''`
    for var in output_vars:
        # Check for non-empty string ensures
        if f"{var} != ''" in ensures_norm or f'{var} != ""' in ensures_norm:
            if f"{var} == ''" in guard_norm or f'{var} == ""' in guard_norm:
                return RedundantGuardWarning(
                    llm_eval_state=llm_src,
                    ensures_clause=ensures,
                    guard_state=guard_state,
                    guard_expr=guard,
                    reason=f"The ensures already guarantees `{var} != ''`, "
                           f"so `{var} == ''` can never be true.",
                )

    # Pattern 2: ensures `seq_contains(list, x)` vs guard with `NOT seq_contains`
    contains_match = re.search(r'seq_contains\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)', ensures_norm)
    if contains_match:
        list_var, elem_var = contains_match.groups()
        neg_pattern = f"NOT seq_contains({list_var}, {elem_var})"
        if neg_pattern.lower().replace(" ", "") in guard_norm.lower().replace(" ", ""):
            return RedundantGuardWarning(
                llm_eval_state=llm_src,
                ensures_clause=ensures,
                guard_state=guard_state,
                guard_expr=guard,
                reason=f"The ensures already guarantees `{elem_var}` is in `{list_var}`, "
                       f"so the negation can never be true.",
            )

    return None


def generate_redundant_guard_hints(plan_def: "PlanDef") -> str:
    """Generate hints about redundant guards for the planner prompt."""
    warnings = detect_redundant_guards(plan_def)
    if not warnings:
        return ""

    lines = [
        "## Redundant Guard Warnings",
        "",
        "The following guards may be unreachable due to prior ensures clauses:",
        "",
    ]

    for w in warnings:
        lines.append(f"- **State '{w.guard_state}':** `{w.guard_expr}`")
        lines.append(f"  - Contradicted by ensures: `{w.ensures_clause}`")
        lines.append(f"  - {w.reason}")
        lines.append("")

    return "\n".join(lines)
