"""Precondition propagation analysis for llm_eval ensures clauses.

When an llm_eval produces a variable that flows to a downstream tool call,
the ensures clause must satisfy that tool's precondition. This module
provides dataflow analysis to identify such requirements and generate
actionable hints for the planner.
"""

from __future__ import annotations

import re as _re
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from soteria.utils.schemas import PlanDef, TransitionDef, LLMEvalDef
    from soteria.utils.registry import ToolRegistry, PlanRegistry


@dataclass
class PreconditionRequirement:
    """A precondition requirement that an llm_eval output must satisfy."""

    llm_eval_state: str
    output_var: str
    output_type: str
    downstream_state: str
    downstream_action: str
    precondition: str
    precondition_description: str

    def to_hint(self) -> str:
        """Generate a hint for the planner about this requirement."""
        return (
            f"Variable '{self.output_var}' (from llm_eval at state '{self.llm_eval_state}') "
            f"is used as an argument to '{self.downstream_action}' at state '{self.downstream_state}'. "
            f"Add `{self.precondition}` to the llm_eval ensures clause."
        )


def compute_reachable(start: str, plan_def: "PlanDef") -> set[str]:
    """Compute all states reachable from *start* via BFS."""
    reachable: set[str] = set()
    queue = deque([start])
    while queue:
        state = queue.popleft()
        if state in reachable:
            continue
        reachable.add(state)
        for tdef in plan_def.transitions:
            if tdef.src == state and tdef.dst not in reachable:
                queue.append(tdef.dst)
    return reachable


def _build_outgoing_index(plan_def: "PlanDef") -> dict[str, list["TransitionDef"]]:
    """Index transitions by source state for O(1) lookup."""
    outgoing: dict[str, list["TransitionDef"]] = {}
    for tdef in plan_def.transitions:
        outgoing.setdefault(tdef.src, []).append(tdef)
    return outgoing


def analyze_llm_eval_preconditions(
    plan_def: "PlanDef",
    tool_registry: "ToolRegistry",
    plan_registry: "PlanRegistry | None" = None,
) -> list[PreconditionRequirement]:
    """Find precondition requirements for llm_eval outputs.

    For each llm_eval output variable, traces its dataflow to downstream
    tool calls and extracts the preconditions that must be satisfied.
    """
    requirements: list[PreconditionRequirement] = []

    # Collect all llm_eval outputs keyed by (state, var) to handle duplicates.
    llm_eval_outputs: dict[tuple[str, str], tuple["LLMEvalDef", "TransitionDef"]] = {}
    for tdef in plan_def.transitions:
        if tdef.llm_eval_def is not None:
            for odef in tdef.llm_eval_def.outputs:
                llm_eval_outputs[(tdef.src, odef.name)] = (tdef.llm_eval_def, tdef)

    if not llm_eval_outputs:
        return requirements

    outgoing = _build_outgoing_index(plan_def)

    reachable_cache: dict[str, set[str]] = {}
    for (_, _), (_, llm_tdef) in llm_eval_outputs.items():
        dst = llm_tdef.dst
        if dst not in reachable_cache:
            reachable_cache[dst] = compute_reachable(dst, plan_def)

    for (src, out_var), (llm_eval_def, llm_tdef) in llm_eval_outputs.items():
        llm_dst = llm_tdef.dst
        out_type = next(
            (o.type for o in llm_eval_def.outputs if o.name == out_var), None
        )

        reachable = reachable_cache.get(llm_dst, set())

        for state in reachable:
            for tdef in outgoing.get(state, []):
                if tdef.llm_eval_def is not None:
                    continue
                if not tdef.action or tdef.action in ("noop", "$llm_eval", "$foreach"):
                    continue

                arg_index = _find_var_in_args(out_var, tdef.args)
                if arg_index is None:
                    continue

                action_name = tdef.action
                if action_name.startswith("__invoke__"):
                    plan_name = action_name.removeprefix("__invoke__")
                    if plan_registry is not None and plan_registry.has(plan_name):
                        pre_reqs = _get_subplan_preconditions(
                            plan_name, arg_index, out_var, plan_registry
                        )
                        effective_action = plan_name
                    else:
                        continue
                else:
                    pre_reqs = _get_tool_preconditions(
                        action_name, arg_index, out_var, tool_registry
                    )
                    effective_action = action_name

                for pre_str, pre_desc in pre_reqs:
                    requirements.append(PreconditionRequirement(
                        llm_eval_state=src,
                        output_var=out_var,
                        output_type=out_type or "unknown",
                        downstream_state=state,
                        downstream_action=effective_action,
                        precondition=pre_str,
                        precondition_description=pre_desc,
                    ))

    return requirements


def _find_var_in_args(var_name: str, args: list) -> int | None:
    """Find the index of a variable in a list of arguments."""
    for i, arg in enumerate(args):
        if isinstance(arg, dict) and arg.get("var") == var_name:
            return i
        if isinstance(arg, str) and arg == var_name:
            return i
    return None


def _word_boundary_sub(param_name: str, var_name: str, text: str) -> str:
    """Replace *param_name* with *var_name* at word boundaries."""
    return _re.sub(rf'\b{_re.escape(param_name)}\b', var_name, text)


def _get_tool_preconditions(
    action_name: str,
    arg_index: int,
    var_name: str,
    tool_registry: "ToolRegistry",
) -> list[tuple[str, str]]:
    """Extract preconditions from a tool contract that apply to a specific argument."""
    tool_def = tool_registry.defs.get(action_name)
    if tool_def is None or tool_def.contract_def is None:
        return []

    pre_str = tool_def.contract_def.pre
    if not pre_str or pre_str == "True":
        return []

    if arg_index >= len(tool_def.parameters):
        return []

    param_name = tool_def.parameters[arg_index].name

    if not _re.search(rf'\b{_re.escape(param_name)}\b', pre_str):
        return []

    adapted_pre = _word_boundary_sub(param_name, var_name, pre_str)

    if f"{param_name} != ''" in pre_str:
        return [(f"{var_name} != ''", f"Tool '{action_name}' requires non-empty string")]
    if f"len({param_name})" in pre_str:
        return [(adapted_pre, f"Tool '{action_name}' has length constraint")]
    return [(adapted_pre, f"Tool '{action_name}' precondition")]


def _get_subplan_preconditions(
    plan_name: str,
    arg_index: int,
    var_name: str,
    plan_registry: "PlanRegistry",
) -> list[tuple[str, str]]:
    """Extract preconditions from a sub-plan's requires block."""
    sub_plan = plan_registry.get_plan(plan_name)
    if sub_plan is None:
        return []

    if arg_index >= len(sub_plan.input_names):
        return []

    param_name = sub_plan.input_names[arg_index]

    if param_name not in sub_plan.input_constraints:
        return []

    constraint_str = str(sub_plan.input_constraints[param_name])
    adapted = _word_boundary_sub(param_name, var_name, constraint_str)

    if '!= ""' in constraint_str:
        return [(f"{var_name} != ''", f"Sub-plan '{plan_name}' requires non-empty input")]
    return [(adapted, f"Sub-plan '{plan_name}' requires condition")]


def generate_precondition_hints(
    plan_def: "PlanDef",
    tool_registry: "ToolRegistry",
    plan_registry: "PlanRegistry | None" = None,
) -> str:
    """Generate a hint section for the planner prompt about llm_eval preconditions.

    Returns a markdown-formatted string describing what ensures clauses should include.
    """
    requirements = analyze_llm_eval_preconditions(plan_def, tool_registry, plan_registry)
    if not requirements:
        return ""

    lines = [
        "## llm_eval Ensures Requirements",
        "",
        "The following preconditions must be satisfied by llm_eval ensures clauses:",
        "",
    ]

    by_state: dict[str, list[PreconditionRequirement]] = {}
    for req in requirements:
        by_state.setdefault(req.llm_eval_state, []).append(req)

    for state, reqs in by_state.items():
        lines.append(f"### State '{state}':")
        for req in reqs:
            lines.append(f"- Variable `{req.output_var}` ({req.output_type}):")
            lines.append(f"  - Used by `{req.downstream_action}` at state `{req.downstream_state}`")
            lines.append(f"  - **Add to ensures:** `{req.precondition}`")
        lines.append("")

    return "\n".join(lines)


def check_llm_eval_ensures_coverage(
    plan_def: "PlanDef",
    tool_registry: "ToolRegistry",
    plan_registry: "PlanRegistry | None" = None,
) -> list[str]:
    """Check if llm_eval ensures clauses cover non-empty-string preconditions.

    Returns a list of warning messages for missing coverage.
    This is a heuristic check — full verification happens in progress.py.
    """
    results: list[str] = []
    requirements = analyze_llm_eval_preconditions(plan_def, tool_registry, plan_registry)

    for req in requirements:
        if f"{req.output_var} != ''" not in req.precondition:
            continue

        llm_tdef = next(
            (t for t in plan_def.transitions
             if t.src == req.llm_eval_state and t.llm_eval_def is not None),
            None,
        )
        if llm_tdef is None:
            continue

        ensures_str = llm_tdef.llm_eval_def.ensures or ""
        if f"{req.output_var} != ''" not in ensures_str:
            results.append(
                f"llm_eval at state '{req.llm_eval_state}' produces '{req.output_var}' "
                f"which is used by '{req.downstream_action}' requiring non-empty value. "
                f"Add `{req.output_var} != ''` to the ensures clause."
            )

    return results
