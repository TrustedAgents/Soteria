"""Plan-as-Dafny-program emission.

Walks the plan DAG and emits a single ``.dfy`` file that IS the plan:
tool contracts → abstract methods, plan execution → Dafny method with
flat state-machine dispatch (one ``if`` block per state in topological
order), ghost state updated at each transition, and spec assertions
inlined at accepting states.

Dafny's own verification infrastructure (Boogie → Z3) generates all VCs:
  - Guard feasibility:       ``assert guard1 || guard2`` + ``assert false`` in else
  - Precondition feasibility: Dafny checks ``requires`` at tool method call sites
  - Ensures hold:             Dafny checks method ``ensures`` at return points
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import z3

from soteria.plan import Plan
from soteria.plan.transition import Transition, Var
from soteria.verify.dafny.types import z3_sort_to_dafny, DeclTracker, _sanitize_dafny_id
from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext
from soteria.verify.dafny.contracts import emit_tool_methods
from soteria.verify.dafny.ghost_state import (
    emit_ghost_update, emit_initial_ghost_state,
    collect_spec_actions, emit_ghost_state_datatype,
)


@dataclass
class EmitterContext:
    plan: Plan
    decls: DeclTracker = field(default_factory=DeclTracker)
    expr_ctx: ExprContext = field(init=False)
    _transition_ids: dict[int, int] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.expr_ctx = ExprContext(decls=self.decls)
        for i, t in enumerate(self.plan.transitions):
            self._transition_ids[id(t)] = i

    def tid(self, t: Transition) -> int:
        """Return a deterministic integer ID for a transition."""
        return self._transition_ids[id(t)]


def emit_dafny(
    plan: Plan,
    specs: Optional[list] = None,
    *,
    tool_registry=None,
    pre_called_context: dict | None = None,
    pre_call_var_map: dict | None = None,
) -> str:
    """Generate a complete .dfy file for the given plan.

    Parameters
    ----------
    plan : Plan
        A compiled, analyzed plan (must have been through ``analyze()``).
    specs : list[Spec] | None
        Optional list of safety specs to assert at accepting states.
    tool_registry : ToolRegistry | None
        Used to derive contracts for spec-referenced actions absent
        from the plan.
    pre_called_context : dict | None
        Map of variable name → ContextEntry for pre-called actions.
        The emitter injects assumed call records into the ghost state
        so specs referencing these actions can still be verified.

    Returns
    -------
    str
        Complete Dafny source code.

    Raises
    ------
    ValueError
        If the plan graph contains cycles (back-edges).
    """
    if _has_back_edges(plan):
        raise ValueError(
            "Dafny backend does not support cyclic plans. "
            "The plan graph contains back-edges (cycles). "
            "Use the Z3 backend or restructure the plan to eliminate cycles."
        )

    ctx = EmitterContext(plan=plan)
    spec_actions = collect_spec_actions(specs)
    ctx.spec_actions = spec_actions  # type: ignore[attr-defined]
    ctx.pre_called_context = pre_called_context  # type: ignore[attr-defined]
    ctx.pre_call_var_map = pre_call_var_map  # type: ignore[attr-defined]

    # For spec actions absent from the plan, derive contracts from the
    # tool registry so ghost state can be generated for them.  Merge into
    # a local copy so the original plan object is not mutated.
    plan_actions = {t.action for t in plan.transitions}
    absent_actions = spec_actions - plan_actions
    original_contracts = plan.contracts
    try:
        if absent_actions and tool_registry:
            supplementary = _supplement_contracts(plan, absent_actions, tool_registry)
            if supplementary:
                plan.contracts = {**plan.contracts, **supplementary}
        ctx.absent_spec_actions = absent_actions  # type: ignore[attr-defined]
        sections: list[str] = []

        # 1. Prelude
        sections.append(_load_prelude())

        # 2. Tool contract methods
        contracts_section = emit_tool_methods(plan, ctx.decls)

        # 3. Plan execution method (triggers type discovery via z3_sort_to_dafny)
        plan_method = _emit_plan_method(ctx, specs)

        # 4. Ghost state datatypes (generated from spec-referenced actions)
        ghost_sections: list[str] = []
        if spec_actions:
            call_records, gs_decl, empty_const = emit_ghost_state_datatype(
                spec_actions, plan, ctx.decls,
            )
            if call_records.strip():
                ghost_sections.append(call_records)
            ghost_sections.append(gs_decl)
            ghost_sections.append(empty_const)
        else:
            ghost_sections.append(
                "datatype GhostState = GhostState(step: int, "
                "provenance: map<string, set<string>>)"
            )
            ghost_sections.append(
                "ghost const EMPTY_GHOST_STATE: GhostState :=\n"
                "  GhostState(0, map[])"
            )

        # Assemble: prelude, then type decls, ghost state, contracts, plan method
        type_decls = "\n\n".join(ctx.decls.declarations())

        parts = [sections[0]]  # prelude
        if type_decls:
            parts.append(f"// --- Plan-specific type declarations ---\n{type_decls}")
        parts.append(
            "// --- Ghost state datatypes ---\n" + "\n\n".join(ghost_sections)
        )
        if contracts_section.strip():
            parts.append(f"// --- Tool contract methods ---\n{contracts_section}")

        # LLM eval axiom methods (generated during plan emission)
        llm_methods = getattr(ctx, '_llm_eval_methods', [])
        if llm_methods:
            parts.append("// --- LLM eval axiom methods ---\n" + "\n\n".join(llm_methods))

        parts.append(f"// --- Plan execution ---\n{plan_method}")

        return "\n\n".join(parts)
    finally:
        plan.contracts = original_contracts


def _supplement_contracts(
    plan: Plan,
    absent_actions: set[str],
    tool_registry,
) -> dict:
    """Derive ActionContract for absent spec actions from the tool registry.

    Returns a dict mapping action names to their derived contracts.
    Does NOT mutate ``plan.contracts``.
    """
    from soteria.utils.compile import compile_contract

    # Collect custom sorts from the plan's typing context
    custom_sorts: dict[str, z3.SortRef] = {}
    for state_types in plan.typing_ctx.values():
        for sort in state_types.values():
            if hasattr(sort, 'name') and callable(sort.name):
                custom_sorts[sort.name()] = sort

    supplementary: dict = {}
    for action in absent_actions:
        if action in plan.contracts:
            continue
        tdef = tool_registry.defs.get(action)
        if tdef is None or tdef.contract_def is None:
            continue
        try:
            contract = compile_contract(action, tdef.contract_def, custom_sorts)
            supplementary[action] = contract
        except Exception as e:
            from loguru import logger
            logger.debug(f"[Dafny] Could not compile contract for absent action {action!r}: {e}")
    return supplementary


def _load_prelude() -> str:
    """Load the static prelude.dfy contents."""
    import pathlib
    prelude_path = pathlib.Path(__file__).parent / "prelude.dfy"
    return prelude_path.read_text()


# ---------------------------------------------------------------------------
# Plan method emission — flat state machine
# ---------------------------------------------------------------------------

def _emit_plan_method(ctx: EmitterContext, specs: Optional[list] = None) -> str:
    """Emit the main plan execution method.

    Uses a flat state-machine style: one ``if (cur_state == N)`` block per
    state in topological order.  Transitions set ``cur_state`` to the
    destination's number.  Terminal states (accepting/halting) ``return``.
    """
    plan = ctx.plan
    lines: list[str] = []

    # Method signature
    input_params = _build_input_params(plan, ctx)
    output_params = _build_output_params(plan, ctx)
    requires_clauses = _build_requires(plan, ctx)
    ensures_clauses = _build_ensures(plan, ctx)

    all_out = list(output_params)
    if plan.halting:
        all_out.append("ghost accepted: bool")

    num_states = len(plan.states)
    split_attr = " {:vcs_split_on_every_assert}" if num_states > 10 else ""
    lines.append(f"method{split_attr} ExecutePlan({', '.join(input_params)})")
    if all_out:
        lines.append(f"  returns ({', '.join(all_out)})")
    for r in requires_clauses:
        lines.append(f"  requires {r}")
    for e in ensures_clauses:
        if plan.halting:
            lines.append(f"  ensures accepted ==> {e}")
        else:
            lines.append(f"  ensures {e}")
    lines.append("{")

    # Ghost state initialization
    lines.append(emit_initial_ghost_state("  "))

    # Hoist all plan variables
    hoisted = _emit_hoisted_vars(plan, ctx)
    lines.extend(hoisted)

    ctx._specs_for_hints = specs or []  # type: ignore[attr-defined]

    # Hoist ghost index variables for spec-action call record lemmas
    spec_actions = getattr(ctx, 'spec_actions', set())
    if spec_actions:
        for t in plan.transitions:
            if t.action in spec_actions and plan.contracts.get(t.action):
                safe = _sanitize_dafny_id(t.action)
                lines.append(f"  ghost var gi_{safe}_{ctx.tid(t)}: int := -1;")

    # Pre-call blocks for absent spec actions that were auto-looked-up.
    # Injects nondeterministic call records so specs can be satisfied
    # even though the action is not in the plan's transitions.
    # Only inject for absent actions that co-occur in specs with at
    # least one plan action — otherwise trivial plans inherit phantom
    # ghost records from prior subgoals.
    absent = getattr(ctx, 'absent_spec_actions', set())
    pre_called = getattr(ctx, 'pre_called_context', None)
    pre_called_action_set: set[str] = set()
    plan_action_set = {t.action for t in plan.transitions
                       if not t.action.startswith("$")}
    if absent and pre_called and specs:
        relevant_absent: set[str] = set()
        for spec in specs:
            sa = collect_spec_actions([spec])
            if sa & plan_action_set:
                relevant_absent |= (sa & absent)
        pre_called_action_set = _derive_pre_called_actions(
            pre_called, relevant_absent,
        )
        for action in sorted(pre_called_action_set):
            if plan.contracts.get(action):
                safe = _sanitize_dafny_id(action)
                lines.append(f"  ghost var gi_{safe}_pre: int := -1;")
    lines.append("")

    if pre_called_action_set:
        lines.extend(_emit_pre_call_blocks(ctx, relevant_absent, pre_called))
        lines.append("")

    # Build state numbering in topological order
    topo = _topological_order(plan)
    state_num: dict[str, int] = {s: i for i, s in enumerate(topo)}

    initial = next(iter(plan.initial_states))
    lines.append(f"  var cur_state: int := {state_num[initial]};")
    lines.append("")

    # Emit one if-block per state in topological order
    for state in topo:
        lines.extend(_emit_state_block(ctx, state, state_num, specs))
        lines.append("")

    lines.append("}")
    return "\n".join(lines)


def _emit_pre_call_blocks(
    ctx: EmitterContext,
    absent_actions: set[str],
    pre_called_context: dict,
) -> list[str]:
    """Emit Dafny blocks that assume pre-existing call records for
    absent spec actions that were auto-looked-up.

    For each absent action with a contract, declares a nondeterministic
    result variable, appends a call record to the ghost log, and seeds
    provenance for plan input variables.
    """
    from soteria.verify.dafny.types import z3_sort_to_dafny
    plan = ctx.plan
    indent = "  "
    lines: list[str] = []

    # Determine which absent actions were actually pre-called.
    # Preserve insertion order from pre_called_context (which follows
    # the chronological trace order) so ghost record step values
    # match actual execution ordering for HappensBefore specs.
    pre_called_actions = _derive_pre_called_actions(
        pre_called_context, absent_actions=absent_actions,
    )
    ordered_actions = [
        key[1:-7] for key in pre_called_context
        if key.startswith("$") and key.endswith("_result")
        and key[1:-7] in pre_called_actions
    ]

    if ordered_actions:
        lines.append(f"{indent}// --- Pre-call assumptions (auto-lookup actions) ---")

    for action in ordered_actions:
        contract = plan.contracts.get(action)
        if contract is None:
            continue
        safe = _sanitize_dafny_id(action)
        result_sort = z3_sort_to_dafny(contract.result.sort(), ctx.decls)

        # Declare nondeterministic result.
        # NOTE: nondeterministic results are sound for temporal specs
        # (HappensBefore) but overapproximate for value-dependent specs
        # (Constraint).  This matches the existing "opaque return fields"
        # limitation for {:axiom} methods.
        lines.append(f"{indent}var pre_r_{safe}: {result_sort} := *;")

        # Build call record fields: step, params, result
        record_fields = ["gs.step"]
        for p in contract.params:
            raw_pname = p.decl().name()
            safe_pname = _sanitize_dafny_id(raw_pname)
            psort = z3_sort_to_dafny(p.sort(), ctx.decls)
            # Compare raw name against plan.input_names (unsanitized),
            # but emit the sanitized identifier in Dafny code.
            if raw_pname in (plan.input_names or []):
                record_fields.append(safe_pname)
            else:
                lines.append(f"{indent}var pre_in_{safe_pname}_{safe}: {psort} := *;")
                record_fields.append(f"pre_in_{safe_pname}_{safe}")
        record_fields.append(f"pre_r_{safe}")

        record_type = f"CallRecord_{safe}"
        record_expr = f"{record_type}({', '.join(record_fields)})"

        # Update ghost state: increment step, append record, seed provenance.
        # Use pre_call_var_map to seed provenance only for plan input
        # variables that actually derive from this pre-call.  When the
        # map is unavailable (first subgoal — execution context only has
        # $..._result entries so pre_call_var_map is empty), seed nothing:
        # plans that hardcode values without establishing actual data flow
        # from the pre-called action must be rejected.  The planner can
        # fix this by including the action in the plan or invoking a
        # sub-plan that does (e.g. update_flights).
        prov_updates: list[str] = []
        var_map = getattr(ctx, 'pre_call_var_map', None)
        lookup_key = f"${action}_result"
        if var_map and lookup_key in var_map:
            derived_vars = var_map[lookup_key]
            target_vars = sorted(
                v for v in (plan.input_names or [])
                if v in derived_vars
            )
        else:
            target_vars = []
        for iname in target_vars:
            safe_iname = _sanitize_dafny_id(iname)
            # Union with existing provenance so multiple pre-calls
            # accumulate rather than overwrite.
            prov_updates.append(
                f'["{safe_iname}" := (if "{safe_iname}" in gs.provenance '
                f'then gs.provenance["{safe_iname}"] else {{}}) '
                f'+ {{"{safe}.result"}}]'
            )

        lines.append(f"{indent}gs := gs.(")
        lines.append(f"{indent}  step := gs.step + 1,")
        lines.append(f"{indent}  log_{safe} := gs.log_{safe} + [{record_expr}]")
        if prov_updates:
            lines[-1] += ","
            lines.append(f"{indent}  provenance := gs.provenance")
            for pu in prov_updates:
                lines.append(f"{indent}    {pu}")
        lines.append(f"{indent});")

        # Ghost lemma assertions: tie the pre-call record to known values
        # so Dafny can find witnesses for existential quantifiers at
        # accepting states.  Uses a saved index that survives subsequent
        # ghost state mutations (append-only log: index stays valid).
        log = f"gs.log_{safe}"
        idx_var = f"gi_{safe}_pre"
        lines.append(f"{indent}{idx_var} := |{log}| - 1;")
        lines.append(f"{indent}assert 0 <= {idx_var} < |{log}|;")
        lines.append(f"{indent}assert {log}[{idx_var}].step == gs.step - 1;")

    return lines


def _build_input_params(plan: Plan, ctx: EmitterContext) -> list[str]:
    params = []
    for name in plan.input_names:
        if name in plan.typing_ctx.get(plan.initial_label, {}):
            sort = plan.typing_ctx[plan.initial_label][name]
            dfy_type = z3_sort_to_dafny(sort, ctx.decls)
            params.append(f"{_sanitize_dafny_id(name)}: {dfy_type}")
    return params


def _build_output_params(plan: Plan, ctx: EmitterContext) -> list[str]:
    params = []
    for name, sort in plan.output_vars.items():
        dfy_type = z3_sort_to_dafny(sort, ctx.decls)
        params.append(f"out_{_sanitize_dafny_id(name)}: {dfy_type}")
    return params


def _build_requires(plan: Plan, ctx: EmitterContext) -> list[str]:
    clauses = []
    for var, constraint in plan.input_constraints.items():
        dfy = z3_expr_to_dafny(constraint, ctx.expr_ctx)
        if dfy != "true":
            clauses.append(dfy)
    return clauses


def _build_ensures(plan: Plan, ctx: EmitterContext) -> list[str]:
    clauses = []
    for ens in plan.ensures:
        subst = ens
        for oname, osort in plan.output_vars.items():
            old_c = z3.Const(oname, osort)
            new_c = z3.Const(f"out_{_sanitize_dafny_id(oname)}", osort)
            subst = z3.substitute(subst, (old_c, new_c))
        dfy = z3_expr_to_dafny(subst, ctx.expr_ctx)
        if dfy != "true":
            clauses.append(dfy)
    return clauses


def _emit_hoisted_vars(plan: Plan, ctx: EmitterContext) -> list[str]:
    """Declare all non-input plan variables at method top level."""
    lines = []
    declared: set[str] = set(plan.input_names)

    for state_label in plan.states:
        type_ctx = plan.typing_ctx.get(state_label, {})
        for vname, sort in type_ctx.items():
            if vname in declared or vname.startswith("$__result__"):
                continue
            declared.add(vname)
            dfy_type = z3_sort_to_dafny(sort, ctx.decls)
            safe = _sanitize_dafny_id(vname)
            lines.append(f"  var {safe}: {dfy_type};")

    return lines


# ---------------------------------------------------------------------------
# Per-state emission — flat if blocks
# ---------------------------------------------------------------------------

def _emit_state_block(
    ctx: EmitterContext,
    state: str,
    state_num: dict[str, int],
    specs: Optional[list],
) -> list[str]:
    """Emit one ``if (cur_state == N) { ... }`` block for *state*."""
    plan = ctx.plan
    sid = state_num[state]
    ind = "  "  # base indent inside method
    lines: list[str] = []

    lines.append(f"{ind}// === STATE {sid}: {state} ===")
    lines.append(f"{ind}if cur_state == {sid} {{")

    depth = 2  # indent level inside the if block
    di = "  " * depth

    # --- Accepting state ---
    if state in plan.accepting:
        lines.extend(_emit_accepting_state(ctx, state, specs, depth))
        lines.append(f"{di}return;")
        lines.append(f"{ind}}}")
        return lines

    # --- Halting state ---
    if state in plan.halting:
        lines.append(f"{di}// halting state — no postcondition obligations")
        for name in plan.output_vars:
            safe = _sanitize_dafny_id(name)
            lines.append(f"{di}out_{safe} := *;")
        lines.append(f"{di}accepted := false;")
        lines.append(f"{di}return;")
        lines.append(f"{ind}}}")
        return lines

    # --- Regular state: emit guarded transitions ---
    outgoing = plan.transitions_from(state)
    if not outgoing:
        lines.append(f"{di}// (no outgoing transitions — dead state)")
        lines.append(f"{ind}}}")
        return lines

    # Guard feasibility assertion
    guard_exprs = [z3_expr_to_dafny(t.guard, ctx.expr_ctx) for t in outgoing]
    guard_summary = "; ".join(
        f"{t.src}->{t.dst}: {z3_expr_to_dafny(t.guard, ctx.expr_ctx)[:60]}"
        for t in outgoing
    )
    has_llm_eval = any(tt.llm_eval_spec is not None
                       for s in plan.states for tt in plan.transitions_from(s)
                       if tt.dst == state)
    fix_parts = [
        f"No outgoing guard at state '{state}' is satisfiable.",
        f"Guards: {guard_summary}.",
        f"Fix: revise the guards on transitions from '{state}' so at least one is always true.",
    ]
    if has_llm_eval:
        fix_parts.append(
            "An llm_eval with 'ensures' may have made some branches "
            "unreachable — remove redundant guards that conflict with "
            "the ensures clause."
        )
    vc_info = _vc_json(spec="GuardFeasibility", state=state,
                       msg=f"Guard infeasible at state {state}: no outgoing guard is satisfiable.",
                       fix=" ".join(fix_parts))
    # Call the totality lemma for any lexicographic string comparisons
    # in the guards so Dafny can prove exhaustiveness.
    for a, b in _collect_string_comparisons([t.guard for t in outgoing]):
        a_dfy = z3_expr_to_dafny(a, ctx.expr_ctx)
        b_dfy = z3_expr_to_dafny(b, ctx.expr_ctx)
        lines.append(f"{di}StringOrder_Total({a_dfy}, {b_dfy});")
        lines.append(f"{di}StringOrder_Total({b_dfy}, {a_dfy});")
    lines.append(f"{di}assert {' || '.join(guard_exprs)}; {vc_info}")

    # Emit if/elif/else for each outgoing transition
    for i, t in enumerate(outgoing):
        guard_dfy = z3_expr_to_dafny(t.guard, ctx.expr_ctx)
        if i == 0:
            lines.append(f"{di}if {guard_dfy} {{")
        else:
            lines.append(f"{di}}} else if {guard_dfy} {{")

        body = _emit_transition_body(ctx, t, state_num, depth + 1)
        lines.extend(body)

    # Else branch: assert false (guards must be exhaustive)
    else_fix_parts = [
        f"The else branch at state '{state}' was reached, meaning no "
        f"outgoing guard matched.",
        f"Guards checked: {guard_summary}.",
        f"Fix: add an 'otherwise' / else branch, or ensure the existing "
        f"guards cover all possible variable values at this state.",
    ]
    else_vc = _vc_json(spec="GuardFeasibility", state=state,
                       msg=f"Else branch at {state} should be unreachable.",
                       fix=" ".join(else_fix_parts))
    lines.append(f"{di}}} else {{")
    lines.append(f"{di}  assert false; {else_vc}")
    lines.append(f"{di}}}")

    lines.append(f"{ind}}}")
    return lines


def _emit_transition_body(
    ctx: EmitterContext,
    t: Transition,
    state_num: dict[str, int],
    depth: int,
) -> list[str]:
    """Emit the body of one transition branch: tool call + updates + goto."""
    plan = ctx.plan
    indent = "  " * depth
    lines: list[str] = []
    dst_id = state_num.get(t.dst, -1)

    spec_actions = getattr(ctx, 'spec_actions', None)

    # --- LLM eval ---
    if t.llm_eval_spec is not None:
        lines.extend(_emit_llm_eval(ctx, t, depth))
        lines.extend(_emit_variable_updates(ctx, t, depth))
        lines.extend(emit_ghost_update(t, plan, ctx.expr_ctx, indent, spec_actions, tid=ctx.tid(t)))
        lines.append(f"{indent}cur_state := {dst_id};")
        return lines

    # --- Foreach ---
    if t.foreach_spec is not None:
        lines.extend(_emit_foreach(ctx, t, depth))
        lines.extend(_emit_variable_updates(ctx, t, depth))
        lines.extend(emit_ghost_update(t, plan, ctx.expr_ctx, indent, spec_actions, tid=ctx.tid(t)))
        lines.append(f"{indent}cur_state := {dst_id};")
        return lines

    # --- Sub-plan invocation ---
    if t.is_sub_plan:
        lines.extend(_emit_invoke(ctx, t, depth))
        lines.extend(_emit_variable_updates(ctx, t, depth))
        lines.extend(emit_ghost_update(t, plan, ctx.expr_ctx, indent, spec_actions, tid=ctx.tid(t)))
        lines.append(f"{indent}cur_state := {dst_id};")
        return lines

    # --- Regular tool call ---
    if not t.action.startswith("$"):
        safe_action = _sanitize_dafny_id(t.action)
        arg_strs = []
        for arg in t.args:
            if isinstance(arg, Var):
                arg_strs.append(_sanitize_dafny_id(arg.name))
            else:
                arg_strs.append(z3_expr_to_dafny(arg, ctx.expr_ctx))
        args_str = ", ".join(arg_strs)

        result_sort = z3_sort_to_dafny(t.return_type, ctx.decls)
        pre_dsl = _format_precondition(plan, t)
        args_summary = _format_call_args(t)
        fix_parts = [
            f"Precondition of '{t.action}' cannot be proved at {t.src}->{t.dst}.",
            f"Called with: {t.action}({args_summary}).",
            f"The following requires() clauses must all hold:\n{pre_dsl}" if pre_dsl else "",
            f"Fix: add a guard (if/elif) at state '{t.src}' that checks "
            f"the failing condition before calling '{t.action}', or "
            f"strengthen an llm_eval 'ensures' clause in a preceding "
            f"state to guarantee valid argument values.",
        ]
        vc_info = _vc_json(spec="PreconditionFeasibility", state=t.src, action=t.action,
                           msg=f"Precondition of {t.action} may not hold at {t.src}->{t.dst}.",
                           fix=" ".join(p for p in fix_parts if p))
        lines.append(f"{indent}var r_{safe_action}: {result_sort} := {safe_action}({args_str}); {vc_info}")

    # Variable updates (parallel semantics)
    lines.extend(_emit_variable_updates(ctx, t, depth))

    # Ghost state updates
    lines.extend(emit_ghost_update(t, plan, ctx.expr_ctx, indent, spec_actions, tid=ctx.tid(t)))

    # Goto destination state
    lines.append(f"{indent}cur_state := {dst_id};")
    return lines


# ---------------------------------------------------------------------------
# Transition sub-emitters
# ---------------------------------------------------------------------------

def _emit_variable_updates(ctx: EmitterContext, t: Transition, depth: int) -> list[str]:
    """Emit parallel variable updates for a transition."""
    indent = "  " * depth
    lines: list[str] = []

    if not t.update:
        return lines

    from soteria import RESULT_VAR_NAME

    temps = []
    for uname, expr in t.update.items():
        safe = _sanitize_dafny_id(uname)
        subst = expr

        if t.llm_eval_spec is not None:
            result_var = getattr(t, '_dafny_llm_result_var', None)
            if result_var:
                result_const = z3.Const(result_var, t.return_type)
                rv_const = z3.Const(RESULT_VAR_NAME, t.return_type)
                subst = z3.substitute(subst, (rv_const, result_const))
                for fv_name in list(_expr_free_names(subst)):
                    if fv_name.startswith(RESULT_VAR_NAME):
                        old_c = z3.Const(fv_name, t.return_type)
                        subst = z3.substitute(subst, (old_c, result_const))
        elif t.foreach_spec is not None:
            # Map $__foreach_results__ and $__result__ to foreach_results_{tid}
            result_sort = t.foreach_spec.result_sort
            foreach_var = z3.Const(f"foreach_results_{ctx.tid(t)}", result_sort)
            for fv_name in _expr_free_names(subst):
                if fv_name == "$__foreach_results__" or fv_name.startswith(RESULT_VAR_NAME):
                    old_c = z3.Const(fv_name, result_sort)
                    subst = z3.substitute(subst, (old_c, foreach_var))
        elif not t.action.startswith("$"):
            action_safe = _sanitize_dafny_id(t.action)
            result_const = z3.Const(t.result_var_name(), t.return_type)
            clean_result = z3.Const(f"r_{action_safe}", t.return_type)
            subst = z3.substitute(subst, (result_const, clean_result))
            for fv_name in _expr_free_names(subst):
                if fv_name.startswith(RESULT_VAR_NAME):
                    old_c = z3.Const(fv_name, t.return_type)
                    subst = z3.substitute(subst, (old_c, clean_result))

        dfy = z3_expr_to_dafny(subst, ctx.expr_ctx)
        temps.append((safe, dfy))

    if len(temps) > 1:
        for safe, dfy in temps:
            lines.append(f"{indent}var tmp_{safe} := {dfy};")
        for safe, _ in temps:
            lines.append(f"{indent}{safe} := tmp_{safe};")
    elif len(temps) == 1:
        safe, dfy = temps[0]
        lines.append(f"{indent}{safe} := {dfy};")

    return lines


def _emit_llm_eval(ctx: EmitterContext, t: Transition, depth: int) -> list[str]:
    """Emit an LLM eval transition as an axiom method call.

    Returns a single result variable ``llm_result`` of the transition's
    return type.  ``_emit_variable_updates`` then handles destructuring
    via ``$__result__`` substitution.
    """
    indent = "  " * depth
    lines: list[str] = []
    spec = t.llm_eval_spec

    method_name = f"llm_eval_{_sanitize_dafny_id(t.src)}_{_sanitize_dafny_id(t.dst)}_{ctx.tid(t)}"

    from soteria import RESULT_VAR_NAME

    # Collect free variables in ensures (excluding outputs and $__result__)
    output_names_set = set(spec.output_names)
    ens_free = _expr_free_names(spec.ensures) if not z3.is_true(spec.ensures) else set()
    ens_free -= {RESULT_VAR_NAME}
    ens_free -= {n for n in list(ens_free) if n.startswith(RESULT_VAR_NAME)}
    ens_free -= output_names_set

    # Build ensures with $__result__ → result
    result_sort = t.return_type
    result_dfy_sort = z3_sort_to_dafny(result_sort, ctx.decls)
    ens_expr = spec.ensures
    result_clean = z3.Const("result", result_sort)

    # Substitute $__result__ with result
    result_const = z3.Const(RESULT_VAR_NAME, result_sort)
    ens_expr = z3.substitute(ens_expr, (result_const, result_clean))
    if len(spec.output_names) == 1:
        oname_const = z3.Const(spec.output_names[0], spec.output_sorts[0])
        ens_expr = z3.substitute(ens_expr, (oname_const, result_clean))
    else:
        # Multi-output: substitute each output name with its field accessor on result
        if isinstance(result_sort, z3.DatatypeSortRef) and result_sort.num_constructors() > 0:
            ctor = result_sort.constructor(0)
            for ai in range(ctor.arity()):
                accessor = result_sort.accessor(0, ai)
                acc_name = accessor.name()
                for oname, osort in zip(spec.output_names, spec.output_sorts):
                    if acc_name == f"_f_{oname}":
                        oname_const = z3.Const(oname, osort)
                        ens_expr = z3.substitute(ens_expr, (oname_const, accessor(result_clean)))
    # Catch remaining $__result__* references
    for fv in list(_expr_free_names(ens_expr)):
        if fv.startswith(RESULT_VAR_NAME):
            old_c = z3.Const(fv, result_sort)
            ens_expr = z3.substitute(ens_expr, (old_c, result_clean))

    # Emit axiom method
    if not hasattr(ctx, '_llm_eval_methods'):
        ctx._llm_eval_methods = []

    input_params = []
    src_types = ctx.plan.typing_ctx.get(t.src, {})
    for vname in sorted(ens_free):
        if vname in src_types:
            sort = src_types[vname]
            dfy_type = z3_sort_to_dafny(sort, ctx.decls)
            input_params.append(f"{_sanitize_dafny_id(vname)}: {dfy_type}")

    method_lines = [f"method {{:axiom}} {method_name}({', '.join(input_params)})"]
    method_lines.append(f"  returns (result: {result_dfy_sort})")
    if not z3.is_true(ens_expr):
        # Emit ensures as a SINGLE clause (not split into conjuncts).
        # Unlike tool requires (where splitting helps pinpoint failures),
        # llm_eval ensures conjuncts are often interdependent: e.g.,
        # "all(pm.payment_id in user.payment_methods ...)" guards
        # "at_most(lambda pm: user.payment_methods[pm.payment_id].Mid?, ...)".
        # Splitting breaks this because Dafny checks each clause independently.
        #
        # Still unroll quantifiers and wrap index-dependent clauses with
        # bounds guards, but combine everything into one ensures.
        raw_conjuncts = _split_top_and(ens_expr)
        expanded: list[z3.ExprRef] = []
        for c in raw_conjuncts:
            unrolled = _try_unroll_z3_quantifier(c)
            if unrolled is not None:
                expanded.extend(unrolled)
            else:
                expanded.append(c)
        parts: list[str] = []
        for c in expanded:
            c_dfy = z3_expr_to_dafny(c, ctx.expr_ctx)
            guards = _collect_seq_index_guards(c)
            if guards:
                guards_dfy = " && ".join(
                    z3_expr_to_dafny(g, ctx.expr_ctx) for g in guards
                )
                parts.append(f"({guards_dfy} ==> ({c_dfy}))")
            else:
                parts.append(f"({c_dfy})")
        if parts:
            method_lines.append(f"  ensures {' && '.join(parts)}")
    ctx._llm_eval_methods.append("\n".join(method_lines))

    # Emit call — store in a variable that _emit_variable_updates will substitute
    input_args = [_sanitize_dafny_id(v) for v in sorted(ens_free) if v in src_types]
    result_var_name = f"r_llm_{_sanitize_dafny_id(t.src)}"
    lines.append(f"{indent}var {result_var_name}: {result_dfy_sort} := {method_name}({', '.join(input_args)});")

    # Store name for _emit_variable_updates to use
    t._dafny_llm_result_var = result_var_name

    return lines


def _emit_foreach(ctx: EmitterContext, t: Transition, depth: int) -> list[str]:
    """Emit a foreach transition as a Dafny for loop."""
    indent = "  " * depth
    lines: list[str] = []
    fs = t.foreach_spec

    from soteria.utils.z3_types import list_elem_sort as _list_elem_sort, is_list_sort as _is_list_sort
    list_dfy = z3_expr_to_dafny(fs.list_expr, ctx.expr_ctx)
    list_sort = fs.list_expr.sort()
    elem_sort_ref = _list_elem_sort(list_sort) if _is_list_sort(list_sort) else (
        fs.tool_contract.params[0].sort() if fs.tool_contract.params else z3.IntSort())
    elem_sort = z3_sort_to_dafny(elem_sort_ref, ctx.decls)
    result_elem_sort = z3_sort_to_dafny(fs.tool_contract.result.sort(), ctx.decls)
    safe_action = _sanitize_dafny_id(fs.action)

    has_guard = fs.elem_guard is not None and not z3.is_true(fs.elem_guard)
    # Use transition ID to disambiguate variable names when a plan
    # has multiple foreach loops.
    tid = ctx.tid(t)
    res_var = f"foreach_results_{tid}"
    idx_var = f"src_idx_{tid}"

    size_inv = f"|{res_var}| <= fi" if has_guard else f"|{res_var}| == fi"

    lines.append(f"{indent}var {res_var}: seq<{result_elem_sort}> := [];")

    # Ghost witness sequence: idx_var[j] records which input list index
    # produced res_var[j].  Avoids existential quantifiers in
    # the loop invariant — Dafny maintains it via parallel append.
    post = fs.tool_contract.post
    has_post = not z3.is_true(post)
    if has_post:
        lines.append(f"{indent}ghost var {idx_var}: seq<int> := [];")

    lines.append(f"{indent}for fi := 0 to |{list_dfy}|")
    lines.append(f"{indent}  invariant {size_inv}")
    if has_post:
        lines.append(f"{indent}  invariant |{res_var}| == |{idx_var}|")
        witness_inv = _build_foreach_witness_invariant(
            ctx, fs, list_dfy, elem_sort_ref, res_var, idx_var,
        )
        if witness_inv:
            lines.append(f"{indent}  invariant {witness_inv}")

    lines.append(f"{indent}{{")

    # Build tool call args by substituting elem_var with list[fi]
    elem_var_const = z3.Const(fs.elem_var, elem_sort_ref)
    fi_expr_str = f"{list_dfy}[fi]"
    fi_const = z3.Const("__fi_elem__", elem_sort_ref)

    arg_strs = []
    for arg in fs.args_template:
        if isinstance(arg, Var):
            if arg.name == fs.elem_var:
                arg_strs.append(fi_expr_str)
            else:
                arg_strs.append(_sanitize_dafny_id(arg.name))
        else:
            subst_arg = z3.substitute(arg, (elem_var_const, fi_const))
            dfy_arg = z3_expr_to_dafny(subst_arg, ctx.expr_ctx)
            dfy_arg = dfy_arg.replace(_sanitize_dafny_id("__fi_elem__"), fi_expr_str)
            arg_strs.append(dfy_arg)
    call_args = ", ".join(arg_strs)

    foreach_pre_dsl = _format_precondition(ctx.plan, t)
    foreach_fix_parts = [
        f"Precondition of '{fs.action}' cannot be proved for each element "
        f"in the foreach loop at {t.src}->{t.dst}.",
        f"The loop iterates over '{z3_expr_to_dafny(fs.list_expr, ctx.expr_ctx)}' "
        f"and calls {fs.action}({', '.join(call_args.split(', '))}).",
        f"The following requires() clauses must hold for each element:\n{foreach_pre_dsl}" if foreach_pre_dsl else "",
        f"Fix: add an 'ensures' clause to the llm_eval or tool call "
        f"that produces the iterated list, guaranteeing each element "
        f"satisfies the precondition (e.g., all elements are non-empty).",
    ]
    vc_info = _vc_json(spec="PreconditionFeasibility", state=t.src, action=fs.action,
                       msg=f"Precondition of {fs.action} may not hold in foreach at {t.src}->{t.dst}.",
                       fix=" ".join(p for p in foreach_fix_parts if p))

    src_append = f"{idx_var} := {idx_var} + [fi];" if has_post else ""

    if has_guard:
        guard_expr = z3.substitute(fs.elem_guard, (elem_var_const, fi_const))
        guard_dfy = z3_expr_to_dafny(guard_expr, ctx.expr_ctx)
        guard_dfy = guard_dfy.replace(_sanitize_dafny_id("__fi_elem__"), fi_expr_str)
        lines.append(f"{indent}  if {guard_dfy} {{")
        lines.append(f"{indent}    var fr := {safe_action}({call_args}); {vc_info}")
        lines.append(f"{indent}    {res_var} := {res_var} + [fr];")
        if src_append:
            lines.append(f"{indent}    {src_append}")
        lines.append(f"{indent}  }}")
    else:
        lines.append(f"{indent}  var fr := {safe_action}({call_args}); {vc_info}")
        lines.append(f"{indent}  {res_var} := {res_var} + [fr];")
        if src_append:
            lines.append(f"{indent}  {src_append}")

    lines.append(f"{indent}}}")

    # Post-loop proof: derive the existential form from the ghost witness
    # so downstream code can use ``exists j :: ... && post(results[i], list[j])``.
    if has_post:
        post_proof = _build_foreach_post_proof(
            ctx, fs, list_dfy, elem_sort_ref, has_guard, indent,
            res_var, idx_var,
        )
        if post_proof:
            lines.extend(post_proof)

    return lines


def _build_foreach_witness_invariant(
    ctx: EmitterContext,
    fs,
    list_dfy: str,
    elem_sort_ref: z3.SortRef,
    res_var: str,
    idx_var: str,
) -> Optional[str]:
    """Build a witness-based loop invariant using a ghost index sequence."""
    post = fs.tool_contract.post
    if z3.is_true(post):
        return None

    result_sort = fs.tool_contract.result.sort()
    fj = z3.Const("__fj__", result_sort)
    post_expr = z3.substitute(post, (fs.tool_contract.result, fj))

    elem_var_const = z3.Const(fs.elem_var, elem_sort_ref)
    fj_idx = z3.Const("__fj_idx__", elem_sort_ref)
    for i, arg in enumerate(fs.args_template):
        if i >= len(fs.tool_contract.params):
            break
        param = fs.tool_contract.params[i]
        if isinstance(arg, Var) and arg.name == fs.elem_var:
            post_expr = z3.substitute(post_expr, (param, fj_idx))
        elif isinstance(arg, z3.ExprRef):
            subst_arg = z3.substitute(arg, (elem_var_const, fj_idx))
            post_expr = z3.substitute(post_expr, (param, subst_arg))

    post_dfy = z3_expr_to_dafny(post_expr, ctx.expr_ctx)
    post_dfy = post_dfy.replace(_sanitize_dafny_id("__fj__"), f"{res_var}[fj]")
    post_dfy = post_dfy.replace(_sanitize_dafny_id("__fj_idx__"), f"{list_dfy}[{idx_var}[fj]]")

    has_guard = fs.elem_guard is not None and not z3.is_true(fs.elem_guard)
    guard_clause = ""
    if has_guard:
        guard_expr = z3.substitute(fs.elem_guard, (elem_var_const, fj_idx))
        guard_dfy = z3_expr_to_dafny(guard_expr, ctx.expr_ctx)
        guard_dfy = guard_dfy.replace(_sanitize_dafny_id("__fj_idx__"), f"{list_dfy}[{idx_var}[fj]]")
        guard_clause = f"{guard_dfy} && "

    return (
        f"forall fj :: 0 <= fj < |{res_var}| ==> "
        f"0 <= {idx_var}[fj] < fi && {idx_var}[fj] < |{list_dfy}| && "
        f"{guard_clause}"
        f"{post_dfy}"
    )


def _build_foreach_post_proof(
    ctx: EmitterContext,
    fs,
    list_dfy: str,
    elem_sort_ref: z3.SortRef,
    has_guard: bool,
    indent: str,
    res_var: str,
    idx_var: str,
) -> list[str]:
    """Build a post-loop ``forall`` proof block that derives the
    existential form from the ghost witness sequence."""
    post = fs.tool_contract.post
    if z3.is_true(post):
        return []

    result_sort = fs.tool_contract.result.sort()
    fj = z3.Const("__fj__", result_sort)
    post_expr = z3.substitute(post, (fs.tool_contract.result, fj))

    elem_var_const = z3.Const(fs.elem_var, elem_sort_ref)
    fj_idx = z3.Const("__fj_idx__", elem_sort_ref)
    for i, arg in enumerate(fs.args_template):
        if i >= len(fs.tool_contract.params):
            break
        param = fs.tool_contract.params[i]
        if isinstance(arg, Var) and arg.name == fs.elem_var:
            post_expr = z3.substitute(post_expr, (param, fj_idx))
        elif isinstance(arg, z3.ExprRef):
            subst_arg = z3.substitute(arg, (elem_var_const, fj_idx))
            post_expr = z3.substitute(post_expr, (param, subst_arg))

    post_dfy = z3_expr_to_dafny(post_expr, ctx.expr_ctx)
    post_dfy = post_dfy.replace(_sanitize_dafny_id("__fj__"), f"{res_var}[i]")
    post_dfy = post_dfy.replace(_sanitize_dafny_id("__fj_idx__"), f"{list_dfy}[j]")

    guard_clause = ""
    if has_guard:
        guard_expr = z3.substitute(fs.elem_guard, (elem_var_const, fj_idx))
        guard_dfy = z3_expr_to_dafny(guard_expr, ctx.expr_ctx)
        guard_dfy = guard_dfy.replace(_sanitize_dafny_id("__fj_idx__"), f"{list_dfy}[j]")
        guard_clause = f" && {guard_dfy}"

    lines = [
        f"{indent}forall i | 0 <= i < |{res_var}|",
        f"{indent}  ensures exists j :: 0 <= j < |{list_dfy}|{guard_clause} && {post_dfy}",
        f"{indent}{{",
        f"{indent}  assert 0 <= {idx_var}[i] < |{list_dfy}|;",
    ]
    if has_guard:
        guard_witness = guard_clause.replace("[j]", f"[{idx_var}[i]]").lstrip(" && ")
        lines.append(f"{indent}  assert {guard_witness};")
    post_witness = post_dfy.replace("[j]", f"[{idx_var}[i]]")
    lines.append(f"{indent}  assert {post_witness};")
    lines.append(f"{indent}}}")
    return lines


def _emit_invoke(ctx: EmitterContext, t: Transition, depth: int) -> list[str]:
    """Emit a sub-plan invocation as an axiom method call."""
    indent = "  " * depth
    lines: list[str] = []

    safe_action = _sanitize_dafny_id(t.action)
    arg_strs = []
    for arg in t.args:
        if isinstance(arg, Var):
            arg_strs.append(_sanitize_dafny_id(arg.name))
        else:
            arg_strs.append(z3_expr_to_dafny(arg, ctx.expr_ctx))
    args_str = ", ".join(arg_strs)

    result_sort = z3_sort_to_dafny(t.return_type, ctx.decls)
    invoke_pre_dsl = _format_precondition(ctx.plan, t)
    invoke_args_summary = _format_call_args(t)
    invoke_fix_parts = [
        f"Precondition of sub-plan '{t.action}' cannot be proved at {t.src}->{t.dst}.",
        f"Called with: {t.action}({invoke_args_summary}).",
        f"The following requires() clauses must all hold:\n{invoke_pre_dsl}" if invoke_pre_dsl else "",
        f"Fix: add a guard (if/elif) that checks the failing condition "
        f"before invoking '{t.action}', or strengthen an llm_eval "
        f"'ensures' clause in a preceding state to guarantee valid "
        f"argument values.",
    ]
    vc_info = _vc_json(spec="PreconditionFeasibility", state=t.src, action=t.action,
                       msg=f"Precondition of {t.action} may not hold at {t.src}->{t.dst}.",
                       fix=" ".join(p for p in invoke_fix_parts if p))
    lines.append(f"{indent}var r_{safe_action}: {result_sort} := {safe_action}({args_str}); {vc_info}")
    return lines


def _emit_accepting_state(
    ctx: EmitterContext,
    state: str,
    specs: Optional[list],
    depth: int,
) -> list[str]:
    """Emit spec assertions at an accepting state and assign outputs."""
    indent = "  " * depth
    lines: list[str] = []

    # Spec assertions: quantified formulas over ghost call logs
    if specs:
        # Re-assert ghost index facts so triggers fire at this point
        lines.extend(_emit_ghost_index_hints(ctx, indent))
        from soteria.verify.dafny.spec_emitter import emit_spec_assertions
        # Derive the set of actions actually pre-called from the context
        # keys (pattern: $<action>_result → action name).
        pre_called_set: set[str] | None = None
        pcc = getattr(ctx, 'pre_called_context', None)
        if pcc:
            pre_called_set = _derive_pre_called_actions(pcc)
        spec_lines = emit_spec_assertions(
            specs, ctx.plan, ctx.expr_ctx, indent,
            pre_called_actions=pre_called_set,
        )
        lines.extend(spec_lines)

    plan = ctx.plan
    ensures_strs = [str(e) for e in plan.ensures] if plan.ensures else []
    ensures_summary = " AND ".join(ensures_strs) if ensures_strs else "(none)"
    for name in plan.output_vars:
        safe = _sanitize_dafny_id(name)
        ens_fix_parts = [
            f"Plan postcondition may not hold at accepting state '{state}'.",
            f"Postcondition: {ensures_summary}.",
            f"Output variable: {name}.",
            f"Fix: ensure '{name}' is assigned a value satisfying the "
            f"ensures clause on every path to '{state}'. Check that the "
            f"relevant tool call result or llm_eval output is correctly "
            f"stored in '{name}' before reaching this state.",
        ]
        vc_info = _vc_json(spec="EnsuresPostcondition", state=state,
                           msg=f"Plan postcondition may not hold at accepting state {state}.",
                           fix=" ".join(ens_fix_parts))
        lines.append(f"{indent}out_{safe} := {safe}; {vc_info}")

    if plan.halting:
        lines.append(f"{indent}accepted := true;")

    if not plan.output_vars and not plan.halting:
        lines.append(f"{indent}// accepting state {state} (no outputs)")

    return lines


def _emit_ghost_index_hints(ctx: EmitterContext, indent: str) -> list[str]:
    """Re-assert ghost index facts at the accepting state.

    Ghost lemma assertions are emitted inside per-state if-blocks when
    call records are appended.  Although the ghost index variables are
    method-scoped, Dafny's trigger-based quantifier instantiation needs
    the facts restated near the quantified spec assertions to fire.
    """
    plan = ctx.plan
    spec_actions = getattr(ctx, 'spec_actions', set())
    if not spec_actions:
        return []

    from soteria.plan.transition import Var
    lines: list[str] = []
    for t in plan.transitions:
        if t.action not in spec_actions:
            continue
        contract = plan.contracts.get(t.action)
        if contract is None:
            continue
        safe = _sanitize_dafny_id(t.action)
        gi = f"gi_{safe}_{ctx.tid(t)}"
        log = f"gs.log_{safe}"
        entry = f"{log}[{gi}]"
        param_asserts = []
        for i, p in enumerate(contract.params):
            if i >= len(t.args):
                break
            pname = _sanitize_dafny_id(p.decl().name())
            arg = t.args[i]
            if isinstance(arg, Var):
                arg_dfy = _sanitize_dafny_id(arg.name)
            else:
                arg_dfy = z3_expr_to_dafny(arg, ctx.expr_ctx)
            param_asserts.append(f"{indent}  assert {entry}.in_{pname} == {arg_dfy};")
        lines.append(f"{indent}if 0 <= {gi} < |{log}| {{")
        for pa in param_asserts:
            lines.append(pa)
        lines.append(f"{indent}}}")

    # Re-assert pre-call ghost index facts for actions that were called
    # before this plan (e.g. auto-lookups from prior subgoals).
    # Only for actions whose ghost index variables were actually declared
    # (i.e., absent actions that co-occur in specs with plan actions).
    pcc = getattr(ctx, 'pre_called_context', None)
    if pcc:
        plan_action_set = {t.action for t in plan.transitions
                           if not t.action.startswith("$")}
        absent = getattr(ctx, 'absent_spec_actions', set())
        relevant_absent: set[str] = set()
        specs_list = getattr(ctx, '_specs_for_hints', None)
        if specs_list is None:
            relevant_absent = absent
        else:
            for spec in specs_list:
                sa = collect_spec_actions([spec])
                if sa & plan_action_set:
                    relevant_absent |= (sa & absent)
        pre_called_set = _derive_pre_called_actions(pcc, relevant_absent)
        for action in sorted(pre_called_set):
            if plan.contracts.get(action):
                safe = _sanitize_dafny_id(action)
                idx_var = f"gi_{safe}_pre"
                log = f"gs.log_{safe}"
                lines.append(f"{indent}if 0 <= {idx_var} < |{log}| {{")
                lines.append(f"{indent}  assert {log}[{idx_var}].step < gs.step;")
                lines.append(f"{indent}}}")

    return lines


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _topological_order(plan: Plan) -> list[str]:
    """Return states in topological order (sources before targets)."""
    in_degree: dict[str, int] = {s: 0 for s in plan.states}
    for s in plan.states:
        for t in plan.transitions_from(s):
            if t.dst in in_degree:
                in_degree[t.dst] += 1
    queue = deque(s for s in plan.states if in_degree[s] == 0)
    result = []
    while queue:
        s = queue.popleft()
        result.append(s)
        for t in plan.transitions_from(s):
            if t.dst in in_degree:
                in_degree[t.dst] -= 1
                if in_degree[t.dst] == 0:
                    queue.append(t.dst)
    result_set = set(result)
    for s in plan.states:
        if s not in result_set:
            result.append(s)
    return result


def _try_unroll_z3_quantifier(expr: z3.ExprRef) -> list[z3.ExprRef] | None:
    """Unroll a ForAll/Exists over a concrete list into individual Z3 conjuncts/disjuncts.

    Returns None if the expression is not an unrollable quantifier.
    """
    if not z3.is_quantifier(expr) or expr.num_vars() != 1:
        return None
    body = expr.body()
    if not z3.is_implies(body):
        return None
    var_sort = expr.var_sort(0)
    var_name = expr.var_name(0)
    var_const = z3.Const(var_name, var_sort)
    subst_body = z3.substitute_vars(body, var_const)
    guard = subst_body.arg(0)
    inner = subst_body.arg(1)

    from soteria.verify.dafny.expressions import (
        _extract_concrete_list_bound, _extract_list_from_bound,
        _try_extract_list_elements,
    )
    concrete_len = _extract_concrete_list_bound(guard, var_const)
    if concrete_len is None or concrete_len > 16:
        return None
    list_expr = _extract_list_from_bound(guard, var_const)
    if list_expr is None:
        return None
    elements = _try_extract_list_elements(list_expr)
    if elements is None or len(elements) != concrete_len:
        return None

    parts = []
    for elem in elements:
        parts.append(z3.simplify(z3.substitute(inner, (var_const, elem))))
    return parts


def _split_top_and(expr: z3.ExprRef) -> list[z3.ExprRef]:
    """Flatten a top-level Z3 And into individual conjuncts."""
    if z3.is_and(expr):
        result = []
        for i in range(expr.num_args()):
            result.extend(_split_top_and(expr.arg(i)))
        return result
    return [expr]


def _collect_seq_index_guards(expr: z3.ExprRef) -> list[z3.BoolRef]:
    """Find sequence index accesses and return bounds guards.

    Walks the Z3 AST looking for every ``Select(list_elems(s), i)`` and
    emits the tightest guard it can derive:

    * **Concrete index** ``i = IntVal(n)`` → ``list_len(s) > n``
    * **From-end index** ``i = list_len(s) - k`` → ``list_len(s) >= k``
    * **General index** (variable or complex expr) →
      ``0 <= i && i < list_len(s)``

    Guards already covered by a top-level size equality on the same
    sequence (e.g. ``list_len(s) == 2``) are elided.
    """
    from soteria.utils.z3_types import is_list_sort as _is_list_sort

    needed: dict[str, int] = {}  # seq_key -> max concrete index
    needed_from_end: dict[str, int] = {}  # seq_key -> max k for s[-k]
    need_idx_guard: list[tuple[z3.ExprRef, z3.ExprRef]] = []  # (seq, idx)

    def _is_from_end_index(idx: z3.ExprRef, seq: z3.ExprRef) -> int | None:
        """If *idx* is ``list_len(seq) - k`` for concrete k > 0, return k."""
        if not (z3.is_app(idx) and idx.decl().kind() == z3.Z3_OP_SUB
                and idx.num_args() == 2):
            return None
        lhs, rhs = idx.arg(0), idx.arg(1)
        if not (z3.is_app(lhs) and lhs.decl().name() == "list_len"
                and lhs.arg(0).sexpr() == seq.sexpr()
                and z3.is_int_value(rhs)):
            return None
        k = rhs.as_long()
        return k if k > 0 else None

    def _walk(e: z3.ExprRef) -> None:
        if not z3.is_app(e):
            return
        if e.decl().kind() == z3.Z3_OP_SELECT:
            arr = e.arg(0)
            idx = e.arg(1)
            if (z3.is_app(arr) and arr.decl().name() == "list_elems"
                    and _is_list_sort(arr.arg(0).sort())):
                seq = arr.arg(0)
                seq_key = seq.sexpr()
                if z3.is_int_value(idx):
                    iv = idx.as_long()
                    needed[seq_key] = max(needed.get(seq_key, -1), iv)
                else:
                    k = _is_from_end_index(idx, seq)
                    if k is not None:
                        needed_from_end[seq_key] = max(
                            needed_from_end.get(seq_key, 0), k)
                    else:
                        need_idx_guard.append((seq, idx))
        for i in range(e.num_args()):
            _walk(e.arg(i))

    _walk(expr)
    if not needed and not needed_from_end and not need_idx_guard:
        return []

    # Check if expr itself is a size equality that covers the access
    covered: dict[str, int] = {}
    if z3.is_eq(expr) and expr.num_args() == 2:
        for side, other in [(expr.arg(0), expr.arg(1)), (expr.arg(1), expr.arg(0))]:
            if (z3.is_app(side) and side.decl().name() == "list_len"
                    and _is_list_sort(side.arg(0).sort())
                    and z3.is_int_value(other)):
                sk = side.arg(0).sexpr()
                covered[sk] = other.as_long()

    guards: list[z3.BoolRef] = []
    from soteria.utils.z3_types import list_len as _list_len

    for seq_key, max_idx in needed.items():
        if seq_key in covered and covered[seq_key] > max_idx:
            continue
        seq_expr = _find_seq_expr(expr, seq_key)
        if seq_expr is not None:
            guards.append(_list_len(seq_expr) > z3.IntVal(max_idx))

    for seq_key, k in needed_from_end.items():
        if seq_key in covered and covered[seq_key] >= k:
            continue
        seq_expr = _find_seq_expr(expr, seq_key)
        if seq_expr is not None:
            guards.append(_list_len(seq_expr) >= z3.IntVal(k))

    for seq, idx in need_idx_guard:
        if seq.sexpr() in covered:
            continue
        guards.append(z3.And(idx >= z3.IntVal(0),
                             idx < _list_len(seq)))

    return guards


def _find_seq_expr(expr: z3.ExprRef, target_sexpr: str) -> Optional[z3.ExprRef]:
    """Find the Z3 list expression matching a given sexpr key."""
    from soteria.utils.z3_types import is_list_sort as _is_list_sort
    if not z3.is_app(expr):
        return None
    if _is_list_sort(expr.sort()) and expr.sexpr() == target_sexpr:
        return expr
    for i in range(expr.num_args()):
        r = _find_seq_expr(expr.arg(i), target_sexpr)
        if r is not None:
            return r
    if z3.is_quantifier(expr):
        return _find_seq_expr(expr.body(), target_sexpr)
    return None


def _format_precondition(plan: Plan, t: Transition) -> str:
    """Return the precondition as a list of Pythonic ``requires(...)``
    clauses for the LLM fix prompt.

    Splits top-level conjuncts and translates each via
    ``z3_expr_to_dafny`` (produces readable infix), then post-processes
    to Python/DSL syntax.
    """
    contract = plan.contracts.get(t.action)
    if not contract or z3.is_true(contract.pre):
        return ""
    from soteria.verify.dafny.contracts import _split_and
    conjuncts = _split_and(contract.pre)
    ctx = ExprContext(decls=DeclTracker())
    lines = []
    for c in conjuncts:
        dfy = z3_expr_to_dafny(c, ctx)
        py = _dafny_to_python(dfy)
        lines.append(f"  requires({py})")
    return "\n".join(lines)


def _dafny_to_python(dfy: str) -> str:
    """Post-process Dafny syntax to Python/DSL syntax for LLM readability."""
    import re
    s = dfy
    s = s.replace(' && ', ' and ')
    s = s.replace(' || ', ' or ')
    s = s.replace(' ==> ', ' implies ')
    s = re.sub(r'(?<![!=<>])!(?!=)', 'not ', s)
    s = s.replace('""', "''")
    # Strip _p_ or p_ prefix from parameter names (added during contract
    # compilation via compile_contract / derive_plan_contract)
    s = re.sub(r'\b_?p_(\w+)', r'\1', s)
    # Simplify negated equality: not (x == y) → x != y
    s = re.sub(r"not\s*\(\(''\s*==\s*(\w+)\)\)", r"\1 != ''", s)
    s = re.sub(r"not\s*\(\((\w+)\s*==\s*''\)\)", r"\1 != ''", s)
    s = re.sub(r"not\s*\(\((\w+)\s*==\s*(\w+)\)\)", r"\1 != \2", s)
    # |seq| → len(seq)
    s = re.sub(r'\|(\w+)\|', r'len(\1)', s)
    return s


def _format_call_args(t: Transition) -> str:
    """Return a human-readable summary of a transition's call arguments."""
    parts = []
    for arg in t.args:
        if isinstance(arg, Var):
            parts.append(arg.name)
        else:
            parts.append(str(arg))
    return ", ".join(parts)


def _vc_json(**kwargs) -> str:
    """Build an inline @vc JSON comment for error mapping."""
    return f"// @vc{json.dumps(kwargs)}"


def _expr_free_names(expr: z3.ExprRef) -> set[str]:
    """Collect free constant names from an expression."""
    if z3.is_var(expr):
        return set()
    if z3.is_const(expr) and expr.decl().arity() == 0:
        name = expr.decl().name()
        if isinstance(name, str) and "!" not in name:
            return {name}
        return set()
    if z3.is_quantifier(expr):
        return _expr_free_names(expr.body())
    if z3.is_app(expr):
        result: set[str] = set()
        for i in range(expr.num_args()):
            result |= _expr_free_names(expr.arg(i))
        return result
    return set()


def _derive_pre_called_actions(
    pre_called_context: dict,
    absent_actions: set[str] | None = None,
) -> set[str]:
    """Derive action names from pre_called_context keys.

    Keys follow the ``$<action>_result`` pattern.  If *absent_actions*
    is provided, only actions in that set are returned.
    """
    actions: set[str] = set()
    for key in pre_called_context:
        if key.startswith("$") and key.endswith("_result"):
            action = key[1:-7]  # strip $ and _result
            if absent_actions is None or action in absent_actions:
                actions.add(action)
    return actions


def _collect_string_comparisons(
    guards: list[z3.ExprRef],
) -> list[tuple[z3.ExprRef, z3.ExprRef]]:
    """Extract unique (a, b) argument pairs from ``str.<=`` / ``str.<`` nodes."""
    seen: set[tuple[str, str]] = set()
    pairs: list[tuple[z3.ExprRef, z3.ExprRef]] = []

    def _walk(e: z3.ExprRef) -> None:
        if not z3.is_app(e):
            return
        if e.decl().name() in ("str.<=", "str.<") and e.num_args() == 2:
            a, b = e.arg(0), e.arg(1)
            key = (a.sexpr(), b.sexpr())
            rev = (b.sexpr(), a.sexpr())
            if key not in seen and rev not in seen:
                seen.add(key)
                pairs.append((a, b))
        for i in range(e.num_args()):
            _walk(e.arg(i))

    for g in guards:
        _walk(g)
    return pairs


def _has_back_edges(plan: Plan) -> bool:
    """Check if the plan graph contains any cycles (back-edges)."""
    visited: set[str] = set()
    in_stack: set[str] = set()

    def dfs(state: str) -> bool:
        visited.add(state)
        in_stack.add(state)
        for t in plan.transitions_from(state):
            if t.dst in in_stack:
                return True
            if t.dst not in visited and dfs(t.dst):
                return True
        in_stack.discard(state)
        return False

    for s in plan.initial_states:
        if s not in visited and dfs(s):
            return True
    return False
