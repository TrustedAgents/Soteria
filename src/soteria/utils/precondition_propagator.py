"""Precondition propagation analysis for llm_eval ensures clauses.

When an llm_eval produces a variable that flows to a downstream tool call,
the ensures clause must satisfy that tool's precondition. This module
provides dataflow analysis to identify such requirements and generate
actionable hints for the planner.
"""

from __future__ import annotations

import re as _re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from soteria.utils.schemas import PlanDef, TransitionDef, LLMEvalDef
    from soteria.utils.registry import ToolRegistry, PlanRegistry


@dataclass
class PreconditionRequirement:
    """A precondition requirement that an llm_eval output must satisfy."""

    llm_eval_state: str  # State where llm_eval is defined
    output_var: str  # The llm_eval output variable
    output_type: str  # Type of the output variable
    downstream_state: str  # State where the variable is used
    downstream_action: str  # Tool/sub-plan action name
    precondition: str  # Precondition expression (DSL string)
    precondition_description: str  # Human-readable description

    def to_hint(self) -> str:
        """Generate a hint for the planner about this requirement."""
        return (
            f"Variable '{self.output_var}' (from llm_eval at state '{self.llm_eval_state}') "
            f"is used as an argument to '{self.downstream_action}' at state '{self.downstream_state}'. "
            f"Add `{self.precondition}` to the llm_eval ensures clause."
        )


def analyze_llm_eval_preconditions(
    plan_def: "PlanDef",
    tool_registry: "ToolRegistry",
    plan_registry: "PlanRegistry | None" = None,
) -> list[PreconditionRequirement]:
    """Analyze a plan definition to find precondition requirements for llm_eval outputs.

    For each llm_eval output variable, traces its dataflow to downstream
    tool calls and extracts the preconditions that must be satisfied.

    Parameters
    ----------
    plan_def : PlanDef
        The plan definition to analyze.
    tool_registry : ToolRegistry
        Registry containing tool contracts.
    plan_registry : PlanRegistry | None
        Registry containing sub-plan contracts.

    Returns
    -------
    list[PreconditionRequirement]
        List of precondition requirements that llm_eval ensures should include.
    """
    requirements: list[PreconditionRequirement] = []

    # Step 1: Find all llm_eval transitions and their outputs
    llm_eval_outputs: dict[tuple[str, str], tuple[str, "LLMEvalDef", "TransitionDef"]] = {}
    # Maps (llm_eval_state, output_var) -> (state, llm_eval_def, transition_def)

    for tdef in plan_def.transitions:
        if tdef.llm_eval_def is not None:
            for odef in tdef.llm_eval_def.outputs:
                llm_eval_outputs[(tdef.src, odef.name)] = (tdef.src, tdef.llm_eval_def, tdef)

    if not llm_eval_outputs:
        return requirements

    # Step 2: Build a reachability map from each state
    # This helps us find which states can be reached after an llm_eval
    reachable_from: dict[str, set[str]] = {}
    for state in plan_def.states:
        reachable_from[state] = _compute_reachable(state, plan_def)

    # Step 3: For each llm_eval output, find downstream uses as tool arguments
    for (_, out_var), (llm_eval_state, llm_eval_def, llm_tdef) in llm_eval_outputs.items():
        # Find the destination state of the llm_eval transition
        llm_dst = llm_tdef.dst

        # Get type of the output
        out_type = None
        for odef in llm_eval_def.outputs:
            if odef.name == out_var:
                out_type = odef.type
                break

        # Find all states reachable from the llm_eval's destination
        reachable = reachable_from.get(llm_dst, set())
        reachable.add(llm_dst)

        # Check each reachable state's outgoing transitions
        for state in reachable:
            for tdef in plan_def.transitions:
                if tdef.src != state:
                    continue
                if tdef.llm_eval_def is not None:
                    continue  # Skip other llm_evals
                if not tdef.action or tdef.action in ("noop", "$llm_eval", "$foreach"):
                    continue

                # Check if out_var is used as an argument
                arg_index = _find_var_in_args(out_var, tdef.args)
                if arg_index is None:
                    continue

                # Get the precondition for this action
                action_name = tdef.action
                if action_name.startswith("__invoke__"):
                    # Sub-plan invocation - get precondition from plan registry
                    plan_name = action_name.replace("__invoke__", "")
                    if plan_registry is not None and plan_registry.has(plan_name):
                        pre_reqs = _get_subplan_preconditions(
                            plan_name, arg_index, out_var, plan_registry
                        )
                        for pre_str, pre_desc in pre_reqs:
                            requirements.append(PreconditionRequirement(
                                llm_eval_state=llm_eval_state,
                                output_var=out_var,
                                output_type=out_type or "unknown",
                                downstream_state=state,
                                downstream_action=plan_name,
                                precondition=pre_str,
                                precondition_description=pre_desc,
                            ))
                else:
                    # Regular tool call - get precondition from tool registry
                    pre_reqs = _get_tool_preconditions(
                        action_name, arg_index, out_var, tool_registry
                    )
                    for pre_str, pre_desc in pre_reqs:
                        requirements.append(PreconditionRequirement(
                            llm_eval_state=llm_eval_state,
                            output_var=out_var,
                            output_type=out_type or "unknown",
                            downstream_state=state,
                            downstream_action=action_name,
                            precondition=pre_str,
                            precondition_description=pre_desc,
                        ))

    return requirements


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


def _find_var_in_args(var_name: str, args: list) -> int | None:
    """Find the index of a variable in a list of arguments."""
    for i, arg in enumerate(args):
        if isinstance(arg, dict) and arg.get("var") == var_name:
            return i
        elif isinstance(arg, str) and arg == var_name:
            return i
    return None


def _get_tool_preconditions(
    action_name: str,
    arg_index: int,
    var_name: str,
    tool_registry: "ToolRegistry",
) -> list[tuple[str, str]]:
    """Extract preconditions from a tool contract that apply to a specific argument.

    Returns list of (precondition_dsl_string, description) tuples.
    """
    results = []

    # Get the tool definition
    tool_def = tool_registry.defs.get(action_name)
    if tool_def is None:
        return results

    if tool_def.contract_def is None:
        return results

    pre_str = tool_def.contract_def.pre
    if not pre_str or pre_str == "True":
        return results

    # Get the parameter name at this index
    if arg_index >= len(tool_def.parameters):
        return results

    param_name = tool_def.parameters[arg_index].name

    # Check if the precondition references this parameter
    if _re.search(rf'\b{_re.escape(param_name)}\b', pre_str):
        # Substitute parameter name with the variable name (word-boundary aware)
        adapted_pre = _re.sub(rf'\b{_re.escape(param_name)}\b', var_name, pre_str)

        # Common patterns to extract
        if f"{param_name} != ''" in pre_str:
            results.append((f"{var_name} != ''", f"Tool '{action_name}' requires non-empty string"))
        elif f"len({param_name})" in pre_str:
            results.append((adapted_pre, f"Tool '{action_name}' has length constraint"))
        else:
            results.append((adapted_pre, f"Tool '{action_name}' precondition"))

    return results


def _get_subplan_preconditions(
    plan_name: str,
    arg_index: int,
    var_name: str,
    plan_registry: "PlanRegistry",
) -> list[tuple[str, str]]:
    """Extract preconditions from a sub-plan's requires block.

    Returns list of (precondition_dsl_string, description) tuples.
    """
    results = []

    sub_plan = plan_registry.get_plan(plan_name)
    if sub_plan is None:
        return results

    # Get the input parameter name at this index
    if arg_index >= len(sub_plan.input_names):
        return results

    param_name = sub_plan.input_names[arg_index]

    # Check input_constraints for this parameter
    if param_name in sub_plan.input_constraints:
        # The constraint is a Z3 expression - try to convert to DSL string
        constraint = sub_plan.input_constraints[param_name]
        # For now, extract common patterns
        constraint_str = str(constraint)

        # Substitute parameter name with variable name (word-boundary aware)
        adapted = _re.sub(rf'\b{_re.escape(param_name)}\b', var_name, constraint_str)

        if f"!= \"\"" in constraint_str or f'!= ""' in constraint_str:
            results.append((f"{var_name} != ''", f"Sub-plan '{plan_name}' requires non-empty input"))
        else:
            results.append((adapted, f"Sub-plan '{plan_name}' requires condition"))

    return results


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

    # Group by llm_eval state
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
    """Check if llm_eval ensures clauses cover required preconditions.

    Returns a list of warning messages for missing coverage.
    """
    warnings = []
    requirements = analyze_llm_eval_preconditions(plan_def, tool_registry, plan_registry)

    for req in requirements:
        # Find the llm_eval transition
        llm_tdef = None
        for tdef in plan_def.transitions:
            if tdef.src == req.llm_eval_state and tdef.llm_eval_def is not None:
                llm_tdef = tdef
                break

        if llm_tdef is None:
            continue

        ensures_str = llm_tdef.llm_eval_def.ensures or ""

        # Check if the precondition pattern is present in ensures
        # This is a heuristic check - full verification happens in progress.py
        if req.output_var in req.precondition:
            # Check for common patterns
            if f"{req.output_var} != ''" in req.precondition:
                if f"{req.output_var} != ''" not in ensures_str:
                    warnings.append(
                        f"llm_eval at state '{req.llm_eval_state}' produces '{req.output_var}' "
                        f"which is used by '{req.downstream_action}' requiring non-empty value. "
                        f"Add `{req.output_var} != ''` to the ensures clause."
                    )

    return warnings
