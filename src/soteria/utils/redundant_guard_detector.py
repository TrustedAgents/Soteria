"""Redundant guard detection for plans with llm_eval ensures clauses.

When an llm_eval ensures clause guarantees a condition (e.g., `x != ''`),
having a guard that tests the negation (e.g., `x == ''`) creates an
unreachable state. This module detects such redundant guards and provides
actionable warnings before verification fails.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from soteria.utils.schemas import PlanDef, LLMEvalDef

from soteria.utils.precondition_propagator import compute_reachable


@dataclass
class RedundantGuardWarning:
    """A warning about a guard that is made impossible by a prior ensures."""

    llm_eval_state: str
    ensures_clause: str
    guard_state: str
    guard_expr: str
    reason: str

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
    results: list[RedundantGuardWarning] = []

    # Collect llm_eval ensures keyed by (src, dst) to avoid collisions.
    llm_eval_info: dict[tuple[str, str], tuple[list[str], "LLMEvalDef"]] = {}
    for tdef in plan_def.transitions:
        if tdef.llm_eval_def is not None:
            output_vars = [o.name for o in tdef.llm_eval_def.outputs]
            llm_eval_info[(tdef.src, tdef.dst)] = (output_vars, tdef.llm_eval_def)

    if not llm_eval_info:
        return results

    reachable_cache: dict[str, set[str]] = {}
    for (_src, dst) in llm_eval_info:
        if dst not in reachable_cache:
            reachable_cache[dst] = compute_reachable(dst, plan_def)

    for (llm_src, llm_dst), (output_vars, llm_def) in llm_eval_info.items():
        ensures = llm_def.ensures or ""
        if not ensures:
            continue

        for state in reachable_cache.get(llm_dst, set()):
            for tdef in plan_def.transitions:
                if tdef.src != state or not tdef.guard or tdef.guard == "otherwise":
                    continue

                warning = _check_contradiction(
                    llm_src, ensures, output_vars, state, tdef.guard
                )
                if warning:
                    results.append(warning)

    return results


def _check_contradiction(
    llm_src: str,
    ensures: str,
    output_vars: list[str],
    guard_state: str,
    guard: str,
) -> RedundantGuardWarning | None:
    """Check if a guard is contradicted by an ensures clause.

    Uses pattern matching for common cases; full precision requires Z3.
    """
    ensures_norm = " ".join(ensures.split())
    guard_norm = " ".join(guard.split())

    # Pattern 1: ensures `x != ''` vs guard `x == ''`
    for var in output_vars:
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
        neg_pattern = f"notseq_contains({list_var},{elem_var})"
        if neg_pattern in guard_norm.lower().replace(" ", ""):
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
    results = detect_redundant_guards(plan_def)
    if not results:
        return ""

    lines = [
        "## Redundant Guard Warnings",
        "",
        "The following guards may be unreachable due to prior ensures clauses:",
        "",
    ]

    for w in results:
        lines.append(f"- **State '{w.guard_state}':** `{w.guard_expr}`")
        lines.append(f"  - Contradicted by ensures: `{w.ensures_clause}`")
        lines.append(f"  - {w.reason}")
        lines.append("")

    return "\n".join(lines)
