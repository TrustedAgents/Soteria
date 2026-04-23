"""Ghost state emission for the Dafny backend.

Generates per-action typed ``CallRecord_<action>`` datatypes, a
``GhostState`` datatype with per-action call logs and a monotonic step
counter, and per-transition ghost update statements.

The ghost state is designed to support correctness spec assertions at
accepting states:
  - **HappensBefore** → step counter comparison between call records
  - **ValueFlows** → provenance set tracking (action.result origins)
  - **Constraint** → typed input/output fields on call records
  - **ForAll/Exists** → quantifiers over ``gs.log_<action>`` sequences
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import z3

from soteria.plan import Plan
from soteria.plan.transition import ActionContract, Transition, Var
from soteria.verify.dafny.types import z3_sort_to_dafny, DeclTracker, _sanitize_dafny_id
from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext

if TYPE_CHECKING:
    from soteria.verify.language.core import Spec

RESULT_VAR_PREFIX = "$__result__"


from soteria.verify.language.pgraph import _free_vars


# ---------------------------------------------------------------------------
# Spec action collection
# ---------------------------------------------------------------------------

def collect_spec_actions(specs: list[Spec] | None) -> set[str]:
    """Walk spec trees to collect all action names referenced by QCall nodes."""
    if not specs:
        return set()
    from soteria.verify.verifier import _collect_actions
    actions: set[str] = set()
    _collect_actions(specs, actions)
    return actions


# ---------------------------------------------------------------------------
# Per-action call record datatype generation
# ---------------------------------------------------------------------------

def emit_call_record_datatype(
    action: str,
    contract: ActionContract,
    decls: DeclTracker,
) -> str:
    """Generate a ``CallRecord_<action>`` Dafny datatype declaration.

    Fields: ``step: int``, one ``in_<param>`` per contract parameter,
    and ``out_result`` for the return value.
    """
    safe = _sanitize_dafny_id(action)
    name = f"CallRecord_{safe}"

    fields: list[str] = ["step: int"]
    for p in contract.params:
        pname = _sanitize_dafny_id(p.decl().name())
        psort = z3_sort_to_dafny(p.sort(), decls)
        fields.append(f"in_{pname}: {psort}")
    result_sort = z3_sort_to_dafny(contract.result.sort(), decls)
    fields.append(f"out_result: {result_sort}")

    return f"datatype {name} = {name}({', '.join(fields)})"


# ---------------------------------------------------------------------------
# GhostState datatype generation
# ---------------------------------------------------------------------------

def emit_ghost_state_datatype(
    spec_actions: set[str],
    plan: Plan,
    decls: DeclTracker,
) -> tuple[str, str, str]:
    """Generate the GhostState datatype, empty constant, and call record types.

    Returns
    -------
    (call_record_decls, ghost_state_decl, empty_const)
        Three Dafny source fragments to be emitted in order.
    """
    record_lines: list[str] = []
    gs_fields: list[str] = ["step: int"]

    for action in sorted(spec_actions):
        contract = plan.contracts.get(action)
        if contract is None:
            continue
        record_lines.append(emit_call_record_datatype(action, contract, decls))
        safe = _sanitize_dafny_id(action)
        record_type = f"CallRecord_{safe}"
        gs_fields.append(f"log_{safe}: seq<{record_type}>")

    gs_fields.append("provenance: map<string, set<string>>")

    call_records = "\n".join(record_lines)

    gs_name = "GhostState"
    gs_decl = f"datatype {gs_name} = {gs_name}({', '.join(gs_fields)})"

    # Build empty constant with all logs = []
    empty_parts = ["0"]
    for action in sorted(spec_actions):
        if action in plan.contracts:
            empty_parts.append("[]")
    empty_parts.append("map[]")
    empty_const = (
        f"ghost const EMPTY_GHOST_STATE: {gs_name} :=\n"
        f"  {gs_name}({', '.join(empty_parts)})"
    )

    return call_records, gs_decl, empty_const


# ---------------------------------------------------------------------------
# Per-transition ghost update emission
# ---------------------------------------------------------------------------

def emit_ghost_update(
    t: Transition,
    plan: Plan,
    ctx: ExprContext,
    indent: str,
    spec_actions: set[str] | None = None,
    *,
    tid: int,
) -> list[str]:
    """Generate Dafny statements to update ghost state after a transition.

    If the transition's action is in *spec_actions*, emits a typed call
    record append and step increment.  Otherwise emits only provenance
    updates and step increment.
    """
    lines: list[str] = []
    action = t.action

    if action.startswith("$llm_eval"):
        # No Dafny method call, but variable assignments still need
        # provenance tracking (e.g., llm_eval output derives from its
        # input variables).
        prov = _build_llm_eval_provenance(t)
        if prov:
            lines.append(f"{indent}gs := gs.(")
            lines.append(f"{indent}  step := gs.step + 1,")
            lines.append(f"{indent}  provenance := gs.provenance")
            for pu in prov:
                lines.append(f"{indent}    {pu}")
            lines.append(f"{indent});")
            lines.extend(_emit_provenance_hints(prov, indent))
        else:
            lines.append(f"{indent}gs := gs.(step := gs.step + 1);")
        return lines

    safe_action = _sanitize_dafny_id(action)
    from soteria import RESULT_VAR_NAME

    # Determine if this action needs a typed call record
    needs_record = spec_actions is not None and action in spec_actions

    if needs_record:
        # Build typed call record with actual argument values and result
        contract = plan.contracts.get(action)
        if contract is not None:
            record_fields = [f"gs.step"]

            # Input argument values
            for i, p in enumerate(contract.params):
                if i < len(t.args):
                    arg = t.args[i]
                    if isinstance(arg, Var):
                        record_fields.append(_sanitize_dafny_id(arg.name))
                    else:
                        record_fields.append(z3_expr_to_dafny(arg, ctx))
                else:
                    record_fields.append(_sanitize_dafny_id(p.decl().name()))

            # Output result value
            record_fields.append(f"r_{safe_action}")

            record_type = f"CallRecord_{safe_action}"
            record_expr = f"{record_type}({', '.join(record_fields)})"

            # Emit functional update: step + log append
            lines.append(f"{indent}gs := gs.(")
            lines.append(f"{indent}  step := gs.step + 1,")
            lines.append(f"{indent}  log_{safe_action} := gs.log_{safe_action} + [{record_expr}]")

            # Provenance updates inline
            prov_updates = _build_provenance_updates(t, safe_action, ctx)
            if prov_updates:
                lines[-1] += ","
                lines.append(f"{indent}  provenance := gs.provenance")
                for pu in prov_updates:
                    lines.append(f"{indent}    {pu}")
            lines.append(f"{indent});")

            # Provenance key hints
            lines.extend(_emit_provenance_hints(prov_updates, indent))

            # Ghost lemma assertions: tie the new log entry's fields
            # to known plan values so Dafny can find witnesses later.
            # Use a saved index so facts survive subsequent appends to
            # the same log (append-only: idx stays valid, entry unchanged).
            log = f"gs.log_{safe_action}"
            idx_var = f"gi_{safe_action}_{tid}"
            # Use method-level ghost var so facts survive to accepting state
            lines.append(f"{indent}{idx_var} := |{log}| - 1;")
            entry = f"{log}[{idx_var}]"
            lines.append(f"{indent}assert 0 <= {idx_var} < |{log}|;")
            lines.append(f"{indent}assert {entry}.out_result == r_{safe_action};")
            lines.append(f"{indent}assert {entry}.step == gs.step - 1;")
            for i, p in enumerate(contract.params):
                if i >= len(t.args):
                    break
                pname = _sanitize_dafny_id(p.decl().name())
                arg = t.args[i]
                if isinstance(arg, Var):
                    arg_dfy = _sanitize_dafny_id(arg.name)
                else:
                    arg_dfy = z3_expr_to_dafny(arg, ctx)
                lines.append(f"{indent}assert {entry}.in_{pname} == {arg_dfy};")

            return lines

    # Non-spec action: just increment step and update provenance
    prov_updates = _build_provenance_updates(t, safe_action, ctx)
    if prov_updates:
        lines.append(f"{indent}gs := gs.(")
        lines.append(f"{indent}  step := gs.step + 1,")
        lines.append(f"{indent}  provenance := gs.provenance")
        for pu in prov_updates:
            lines.append(f"{indent}    {pu}")
        lines.append(f"{indent});")
        lines.extend(_emit_provenance_hints(prov_updates, indent))
    else:
        lines.append(f"{indent}gs := gs.(step := gs.step + 1);")

    return lines


def _emit_provenance_hints(
    prov_updates: list[str],
    indent: str,
) -> list[str]:
    """Emit assertions about provenance after a ghost update.

    Dafny sometimes loses track of map keys/values across chained
    functional updates.  These hints are trivially true and help the
    solver propagate provenance facts to later states.
    """
    import re as _re
    lines: list[str] = []
    for pu in prov_updates:
        m = _re.match(r'\["([^"]+)"\s*:=\s*(.*)\]$', pu)
        if m:
            key = m.group(1)
            value = m.group(2)
            lines.append(f'{indent}assert "{key}" in gs.provenance;')
            lines.append(f'{indent}assert gs.provenance["{key}"] == {value};')
    return lines


def build_provenance_updates_from_dict(
    provenance: dict[str, frozenset[str]],
    safe_action: str,
) -> list[str]:
    """Build Dafny provenance map update fragments from a provenance dict.

    Shared by both normal plan ghost updates and trajectory replay.

    Parameters
    ----------
    provenance : dict[str, frozenset[str]]
        Output-var → input-vars dependency map (same format as
        ``TraceEvent.provenance``).
    safe_action : str
        Sanitized action name for the ``"{action}.result"`` tag.

    Returns
    -------
    list[str]
        Dafny map-update fragments like
        ``["{var}" := {"{action}.result"}]``.
    """
    from soteria import RESULT_VAR_NAME
    updates: list[str] = []
    for out_var, deps in provenance.items():
        if out_var.startswith("$"):
            continue
        safe_var = _sanitize_dafny_id(out_var)
        # Determine provenance sources: deps that reference $__result__
        # trace to the action result; other deps inherit from their
        # own provenance entries.
        has_result_dep = any(
            d == RESULT_VAR_NAME or d.startswith(RESULT_VAR_NAME)
            or d.startswith("$__foreach")
            for d in deps
        )
        non_result_deps = sorted(
            d for d in deps
            if d != RESULT_VAR_NAME and not d.startswith("$")
        )
        parts: list[str] = []
        if has_result_dep:
            parts.append(f'{{"{safe_action}.result"}}')
        for v in non_result_deps:
            parts.append(
                f'(if "{_sanitize_dafny_id(v)}" in gs.provenance '
                f'then gs.provenance["{_sanitize_dafny_id(v)}"] else {{}})'
            )
        if parts:
            union = " + ".join(parts)
            updates.append(f'["{safe_var}" := {union}]')
    return updates


def _build_provenance_updates(
    t: Transition,
    safe_action: str,
    ctx: ExprContext,
) -> list[str]:
    """Build provenance map update fragments for a transition.

    Delegates to :func:`build_provenance_updates_from_dict` after
    computing the provenance dict from the transition's structure.
    """
    from soteria import RESULT_VAR_NAME
    prov: dict[str, frozenset[str]] = {}

    result_var_name = t.result_var_name()
    prov[result_var_name] = frozenset({RESULT_VAR_NAME})

    for uname, expr in t.update.items():
        prov[uname] = _free_vars(expr)

    return build_provenance_updates_from_dict(prov, safe_action)


def _build_llm_eval_provenance(t: Transition) -> list[str]:
    """Build provenance updates for a $llm_eval transition.

    Delegates to :func:`build_provenance_updates_from_dict` after
    computing the provenance dict from the transition's update
    expressions and argument variables.
    """
    from soteria import RESULT_VAR_NAME
    prov: dict[str, frozenset[str]] = {}

    for uname, expr in t.update.items():
        if uname.startswith("$"):
            continue
        fv = _free_vars(expr)
        deps: set[str] = set(fv)
        for arg in t.args:
            if isinstance(arg, Var):
                deps.add(arg.name)
            elif z3.is_expr(arg):
                deps |= _free_vars(arg)
        deps.discard(RESULT_VAR_NAME)
        deps = {d for d in deps if not d.startswith("$")}
        prov[uname] = frozenset(deps)

    return build_provenance_updates_from_dict(prov, _sanitize_dafny_id(t.action))


def emit_initial_ghost_state(indent: str = "    ") -> str:
    """Emit initialization of the ghost state variable."""
    return f"{indent}ghost var gs: GhostState := EMPTY_GHOST_STATE;"
