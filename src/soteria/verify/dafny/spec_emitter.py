"""Spec AST → Dafny quantified assertion translation.

Walks the spec tree and generates Dafny ``assert`` statements to be
placed at accepting states.  All quantifiers (ForAll/Exists) become
Dafny ``forall``/``exists`` over ghost call log sequences.

Translation rules:
  - ``ForAll(c, body)``    → ``forall i :: bounds(i) ==> body[c := log[i]]``
  - ``Exists(c, body)``    → ``exists i :: bounds(i) && body[c := log[i]]``
  - ``HappensBefore(a,b)`` → ``log_a[i].step < log_b[j].step``
  - ``ValueFlows(f, t)``   → provenance ghost check
  - ``Constraint(p, refs)``→ ``p(ref1, ref2, ...)`` translated via z3_expr_to_dafny
  - ``And(a, b, ...)``     → ``(a && b && ...)``
  - ``Or(a, b, ...)``      → ``(a || b || ...)``
"""
from __future__ import annotations

import json
import re
from typing import Optional

import z3

from soteria.plan import Plan
from soteria.plan.transition import ActionContract
from soteria.verify.dafny.types import z3_sort_to_dafny, DeclTracker, _sanitize_dafny_id
from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext


# ---------------------------------------------------------------------------
# Binding context: maps QCall names → (action, index_var_name, log_accessor)
# ---------------------------------------------------------------------------

class _Binding:
    """Tracks how a QCall is bound in the Dafny quantifier nesting."""

    def __init__(self, qcall_name: str, action: str, idx_var: str, log_field: str):
        self.qcall_name = qcall_name
        self.action = action
        self.idx_var = idx_var
        self.log_field = log_field

    def record_expr(self) -> str:
        return f"gs.{self.log_field}[{self.idx_var}]"

    def input_field(self, param_name: str) -> str:
        return f"{self.record_expr()}.in_{_sanitize_dafny_id(param_name)}"

    def output_field(self) -> str:
        return f"{self.record_expr()}.out_result"

    def step_expr(self) -> str:
        return f"{self.record_expr()}.step"


def _build_arg_provenance_map(plan: Plan) -> dict[tuple[str, str], set[str]]:
    """Map (action, param_name) → {plan variable names} from transitions.

    For each tool-calling transition, extracts the free variables of
    each argument expression and records them under the contract
    parameter name.  Used by ``_emit_value_flows`` to resolve
    ``input_of(c, "param")`` to the plan variables whose provenance
    should be checked.
    """
    from soteria.plan.transition import Var
    from soteria.verify.dafny.ghost_state import _free_vars

    result: dict[tuple[str, str], set[str]] = {}
    for t in plan.transitions:
        if t.action.startswith("$"):
            continue
        contract = t.contract
        if contract is None:
            continue
        for i, p in enumerate(contract.params):
            if i >= len(t.args):
                break
            pname = p.decl().name()
            arg = t.args[i]
            key = (t.action, pname)
            if isinstance(arg, Var):
                result.setdefault(key, set()).add(arg.name)
            elif z3.is_expr(arg):
                fv = _free_vars(arg)
                plan_vars = {v for v in fv
                             if not v.startswith("$") and "!" not in v}
                result.setdefault(key, set()).update(plan_vars)
    return result


class _EmitCtx:
    """Accumulates bindings and quantifier structure during spec walk."""

    def __init__(self, plan: Plan, expr_ctx: ExprContext):
        self.plan = plan
        self.expr_ctx = expr_ctx
        self.bindings: dict[str, _Binding] = {}
        self._idx_counter = 0
        self.arg_prov = _build_arg_provenance_map(plan)

    def fresh_idx(self, qcall_name: str) -> str:
        self._idx_counter += 1
        return f"i_{_sanitize_dafny_id(qcall_name)}_{self._idx_counter}"

    def bind(self, qcall_name: str, action: str) -> _Binding:
        idx_var = self.fresh_idx(qcall_name)
        safe_action = _sanitize_dafny_id(action)
        log_field = f"log_{safe_action}"
        b = _Binding(qcall_name, action, idx_var, log_field)
        self.bindings[qcall_name] = b
        return b

    def get(self, qcall_name: str) -> _Binding | None:
        return self.bindings.get(qcall_name)

    def _resolve_param_name(self, action: str, index: int | str) -> str:
        """Resolve a parameter index/name to the contract parameter name."""
        contract = self.plan.contracts.get(action)
        if contract is None:
            if isinstance(index, str):
                return index
            return f"arg{index}"
        if isinstance(index, int):
            if index < len(contract.params):
                return contract.params[index].decl().name()
            return f"arg{index}"
        for p in contract.params:
            if p.decl().name() == index or p.decl().name() == f"_p_{index}":
                return p.decl().name()
        return index


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def emit_spec_assertions(
    specs: list,
    plan: Plan,
    expr_ctx: ExprContext,
    indent: str = "    ",
    pre_called_actions: set[str] | None = None,
) -> list[str]:
    """Generate Dafny assertion strings for all specs.

    Called at accepting states.  Each spec becomes one ``assert ...;``
    statement with appropriate quantifier nesting.

    *pre_called_actions* is the set of actions that were pre-called
    (e.g., via auto-lookup) and whose contracts were injected into
    ``plan.contracts`` by the emitter.  Specs referencing only plan
    actions and pre-called actions are emitted; others are skipped.
    """
    from soteria.verify.dafny.ghost_state import collect_spec_actions

    plan_actions = {t.action for t in plan.transitions
                    if not t.action.startswith("$")}
    available_actions = plan_actions | (pre_called_actions or set())

    lines: list[str] = []
    for spec in specs:
        spec_actions = collect_spec_actions([spec])
        # A spec is only relevant if at least one of its actions is
        # actually in the plan's transitions.  Pre-called actions can
        # supplement missing actions (e.g., Exists-side), but cannot
        # be the sole reason to emit a spec — otherwise trivial plans
        # (no tool calls) would inherit all prior subgoal specs.
        if not (spec_actions & plan_actions):
            continue
        absent = spec_actions - available_actions
        if absent:
            desc = spec.describe() if hasattr(spec, 'describe') else str(spec)
            lines.append(f"{indent}// SKIP: actions {absent} not available: {desc}")
            continue

        ctx = _EmitCtx(plan, expr_ctx)
        body = _emit_spec(spec, ctx)
        if body is None:
            desc = spec.describe() if hasattr(spec, 'describe') else str(spec)
            lines.append(f"{indent}// SKIP: could not translate spec: {desc}")
            continue
        desc = spec.describe() if hasattr(spec, 'describe') else str(spec)
        fix = spec.fix() if hasattr(spec, 'fix') and callable(spec.fix) else ""
        vc_data = {"spec": "Safety", "msg": _escape(desc)}
        if fix:
            vc_data["fix"] = _escape(fix)
        lines.append(f'{indent}assert {body}; // @vc{json.dumps(vc_data)}')
    return lines


def emit_replay_sanity_assertions(
    specs: list,
    plan: "Plan",
    expr_ctx: "ExprContext",
    indent: str,
    replay_actions: set[str],
) -> list[str]:
    """Assert specs whose actions are all within the replayed trajectory.

    These are sanity checks: if any fails, the replay encoding is
    inconsistent with the prior trajectory (an emitter bug, not a plan
    violation).  Only specs fully satisfiable by the replay are emitted.
    """
    from soteria.verify.dafny.ghost_state import collect_spec_actions

    lines: list[str] = []
    for spec in specs:
        sa = collect_spec_actions([spec])
        if not sa or not sa <= replay_actions:
            continue
        ctx = _EmitCtx(plan, expr_ctx)
        body = _emit_spec(spec, ctx)
        if body is None:
            continue
        desc = spec.describe() if hasattr(spec, 'describe') else str(spec)
        vc_data = {"spec": "ReplaySanity", "msg": _escape(desc)}
        lines.append(f'{indent}assert {body}; // @vc{json.dumps(vc_data)}')
    return lines


def _escape(s: str) -> str:
    return s.replace('"', '\\"').replace('\n', ' ')


# ---------------------------------------------------------------------------
# Spec node dispatch
# ---------------------------------------------------------------------------

def _emit_spec(spec, ctx: _EmitCtx) -> str | None:
    """Recursively translate a spec node to a Dafny expression string."""
    from soteria.verify.language.core import (
        ForallCall, ExistsCall, HappensBefore, ValueFlows,
        Constraint, And, Or, Not, Implies, SameCall,
        InputOf, OutputOf, VarAt,
    )

    if isinstance(spec, ForallCall):
        return _emit_forall_call(spec, ctx)
    if isinstance(spec, ExistsCall):
        return _emit_exists_call(spec, ctx)
    if isinstance(spec, HappensBefore):
        return _emit_happens_before(spec, ctx)
    if isinstance(spec, ValueFlows):
        return _emit_value_flows(spec, ctx)
    if isinstance(spec, Constraint):
        return _emit_constraint(spec, ctx)
    if isinstance(spec, And):
        return _emit_and(spec, ctx)
    if isinstance(spec, Or):
        return _emit_or(spec, ctx)
    if isinstance(spec, Not):
        inner = _emit_spec(spec.child, ctx)
        return f"!({inner})" if inner else None
    if isinstance(spec, Implies):
        p = _emit_spec(spec.premise, ctx)
        q = _emit_spec(spec.conclusion, ctx)
        if p and q:
            return f"({p} ==> {q})"
        return None
    if isinstance(spec, SameCall):
        return _emit_same_call(spec, ctx)

    # Fallback: unknown spec type
    return None


# ---------------------------------------------------------------------------
# ForAll / Exists
# ---------------------------------------------------------------------------

def _emit_forall_call(spec, ctx: _EmitCtx) -> str | None:
    qcall = spec.qcall
    binding = ctx.bind(qcall.name, qcall.action)
    safe_action = _sanitize_dafny_id(qcall.action)
    log_ref = f"gs.log_{safe_action}"

    body = _emit_spec(spec.body, ctx)
    if body is None:
        return None

    trigger = f"{log_ref}[{binding.idx_var}]"
    return (
        f"(forall {binding.idx_var}: int "
        f"{{:trigger {trigger}}} :: "
        f"0 <= {binding.idx_var} < |{log_ref}| "
        f"==> {body})"
    )


def _emit_exists_call(spec, ctx: _EmitCtx) -> str | None:
    qcall = spec.qcall
    binding = ctx.bind(qcall.name, qcall.action)
    safe_action = _sanitize_dafny_id(qcall.action)
    log_ref = f"gs.log_{safe_action}"

    body = _emit_spec(spec.body, ctx)
    if body is None:
        return None

    # If the body doesn't reference the index variable at all, the
    # exists quantifier is equivalent to (|log| > 0 && body).  This
    # avoids Dafny trigger issues where the solver can't instantiate
    # a quantifier whose body doesn't mention the bound variable.
    idx = binding.idx_var
    if idx not in body:
        return f"(|{log_ref}| > 0 && {body})"

    # Split conjuncts: hoist parts independent of idx out of exists.
    dependent, independent = _split_conjuncts(body, idx)

    trigger = f"{log_ref}[{idx}]"
    if dependent:
        exists_part = (
            f"(exists {idx}: int "
            f"{{:trigger {trigger}}} :: "
            f"0 <= {idx} < |{log_ref}| "
            f"&& {' && '.join(dependent)})"
        )
    else:
        exists_part = f"(|{log_ref}| > 0)"

    if independent:
        return "(" + " && ".join(independent + [exists_part]) + ")"
    return exists_part


def _split_conjuncts(body: str, idx_var: str) -> tuple[list[str], list[str]]:
    """Split a conjunction string into parts that reference idx_var and parts that don't."""
    # Only split top-level && conjuncts from an And-generated body.
    # And generates "(a && b && c)"; we strip outer parens and split.
    s = body.strip()
    if s.startswith("(") and s.endswith(")"):
        inner = s[1:-1]
    else:
        inner = s

    # Split on top-level && (not inside nested parens)
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    i = 0
    while i < len(inner):
        c = inner[i]
        if c in "({":
            depth += 1
        elif c in ")}":
            depth -= 1
        if depth == 0 and inner[i:i+2] == "&&":
            parts.append("".join(current).strip())
            current = []
            i += 2
            continue
        current.append(c)
        i += 1
    if current:
        parts.append("".join(current).strip())

    if len(parts) <= 1:
        return [body], []

    dependent = []
    independent = []
    for p in parts:
        if idx_var in p:
            dependent.append(p)
        else:
            independent.append(p)

    return dependent, independent


# ---------------------------------------------------------------------------
# HappensBefore
# ---------------------------------------------------------------------------

def _emit_happens_before(spec, ctx: _EmitCtx) -> str | None:
    before_b = ctx.get(spec.before.name)
    after_b = ctx.get(spec.after.name)
    if before_b is None or after_b is None:
        return None
    return f"{before_b.step_expr()} < {after_b.step_expr()}"


# ---------------------------------------------------------------------------
# ValueFlows — provenance ghost check
# ---------------------------------------------------------------------------

def _emit_value_flows(spec, ctx: _EmitCtx) -> str | None:
    """Encode ValueFlows as a provenance set membership check.

    For ``value_flows(output_of(c_src), input_of(c_dst, param))``:
    Resolves the parameter to the plan variables actually passed as that
    argument (via ``ctx.arg_prov``), then checks that at least one of
    those variables' provenance includes the source action's result tag.
    """
    from soteria.verify.language.core import OutputOf, InputOf

    from_ref = spec.from_ref
    to_ref = spec.to_ref

    src_action = None
    if isinstance(from_ref, OutputOf):
        src_b = ctx.get(from_ref.qcall.name)
        if src_b:
            src_action = src_b.action

    if src_action is None:
        raise RuntimeError(
            f"value_flows emitter: cannot determine source action "
            f"for {spec}"
        )

    safe_src = _sanitize_dafny_id(src_action)
    tag = f'"{safe_src}.result"'

    if not isinstance(to_ref, InputOf):
        raise RuntimeError(
            f"value_flows emitter: destination is not InputOf: {to_ref}"
        )

    dst_b = ctx.get(to_ref.qcall.name)
    if dst_b is None:
        raise RuntimeError(
            f"value_flows emitter: unbound destination qcall "
            f"'{to_ref.qcall.name}'"
        )

    param_name = ctx._resolve_param_name(dst_b.action, to_ref.index)
    plan_vars = ctx.arg_prov.get((dst_b.action, param_name), set())

    if not plan_vars:
        # For replayed actions (absent from plan transitions), resolve
        # the target variable.  Only plan input variables have provenance
        # tracked in the ghost state — parameters not in plan inputs
        # can't participate in value_flows checks.
        contract = ctx.plan.contracts.get(dst_b.action)
        if contract is not None:
            if param_name in (ctx.plan.input_names or []):
                plan_vars = {_sanitize_dafny_id(param_name)}
            else:
                return None
        else:
            raise RuntimeError(
                f"value_flows emitter: no plan variable found for "
                f"{dst_b.action}.{param_name} — the plan has no transition "
                f"calling {dst_b.action} with a traceable argument for "
                f"parameter '{param_name}'"
            )

    parts = []
    for v in sorted(plan_vars):
        safe_v = _sanitize_dafny_id(v)
        parts.append(
            f'{tag} in '
            f'(if "{safe_v}" in gs.provenance '
            f'then gs.provenance["{safe_v}"] else {{}})'
        )

    if len(parts) == 1:
        return parts[0]
    return "(" + " || ".join(parts) + ")"


# ---------------------------------------------------------------------------
# Constraint — Z3 predicate → Dafny expression
# ---------------------------------------------------------------------------

def _emit_constraint(spec, ctx: _EmitCtx) -> str | None:
    """Translate a Constraint spec to a Dafny predicate.

    Resolves VarRefs to ghost log field accesses, applies the Python
    lambda to get a z3 BoolRef, then translates via z3_expr_to_dafny.
    """
    from soteria.verify.language.core import InputOf, OutputOf, VarAt

    # Build z3 symbolic expressions for each var_ref, keeping track
    # of which log fields they map to
    z3_exprs: list[z3.ExprRef] = []
    dafny_substitutions: list[tuple[str, str]] = []

    for ref in spec.var_refs:
        z3_expr, dafny_access = _resolve_var_ref(ref, ctx)
        if z3_expr is None:
            return None
        z3_exprs.append(z3_expr)
        if dafny_access:
            z3_name = z3_expr.decl().name() if z3.is_const(z3_expr) else None
            if z3_name:
                dafny_substitutions.append((z3_name, dafny_access))

    # Apply predicate to get z3 BoolRef
    try:
        pred = spec.predicate(*z3_exprs)
    except Exception:
        return None

    # Translate to Dafny
    dfy = z3_expr_to_dafny(pred, ctx.expr_ctx)

    # Substitute z3 constant names with log field access expressions.
    # Use sanitized names since z3_expr_to_dafny applies _sanitize_dafny_id.
    # Use word-boundary regex to avoid corrupting identifiers that share a prefix.
    for z3_name, dafny_access in dafny_substitutions:
        old = _sanitize_dafny_id(z3_name)
        dfy = re.sub(r'\b' + re.escape(old) + r'\b', dafny_access, dfy)

    return dfy


def _resolve_var_ref(ref, ctx: _EmitCtx) -> tuple[z3.ExprRef | None, str | None]:
    """Resolve a VarRef to (z3_symbolic_expr, dafny_field_access).

    Returns a fresh z3 symbolic constant (for the lambda) and the
    Dafny expression that should replace it in the output.
    """
    from soteria.verify.language.core import InputOf, OutputOf, VarAt

    if isinstance(ref, VarAt):
        return _resolve_var_ref_at(ref, ctx)

    if isinstance(ref, OutputOf):
        binding = ctx.get(ref.qcall.name)
        if binding is None:
            return None, None
        contract = ctx.plan.contracts.get(binding.action)
        if contract is None:
            return None, None
        sort = contract.result.sort()
        sym = z3.Const(f"__out_{binding.qcall_name}__", sort)
        return sym, binding.output_field()

    if isinstance(ref, InputOf):
        binding = ctx.get(ref.qcall.name)
        if binding is None:
            return None, None
        contract = ctx.plan.contracts.get(binding.action)
        if contract is None:
            return None, None
        param_name = ctx._resolve_param_name(binding.action, ref.index)
        # Find param sort
        sort = z3.IntSort()  # fallback
        for p in contract.params:
            if p.decl().name() == param_name:
                sort = p.sort()
                break
        sym = z3.Const(f"__in_{binding.qcall_name}_{_sanitize_dafny_id(param_name)}__", sort)
        return sym, binding.input_field(param_name)

    return None, None


def _resolve_var_ref_at(ref, ctx: _EmitCtx) -> tuple[z3.ExprRef | None, str | None]:
    """Resolve VarAt (e.g., output_of(c).at(c2.before())).

    For ghost-log-based encoding: the log captures the value at call time.
    For DAG plans, the output at call time equals the value at any later
    state (unless reassigned). We use the log entry's output field.
    """
    from soteria.verify.language.core import OutputOf, InputOf

    inner = ref.var_name if hasattr(ref, 'var_name') else ref
    if isinstance(inner, OutputOf):
        return _resolve_var_ref(inner, ctx)
    if isinstance(inner, InputOf):
        return _resolve_var_ref(inner, ctx)
    return None, None


# ---------------------------------------------------------------------------
# SameCall
# ---------------------------------------------------------------------------

def _emit_same_call(spec, ctx: _EmitCtx) -> str | None:
    b1 = ctx.get(spec.call1.name)
    b2 = ctx.get(spec.call2.name)
    if b1 is None or b2 is None:
        return None
    if b1.action != b2.action:
        return "false"
    return f"{b1.idx_var} == {b2.idx_var}"


# ---------------------------------------------------------------------------
# And / Or
# ---------------------------------------------------------------------------

def _emit_and(spec, ctx: _EmitCtx) -> str | None:
    parts = []
    for child in spec.children:
        p = _emit_spec(child, ctx)
        if p is None:
            return None
        parts.append(p)
    if not parts:
        return "true"
    if len(parts) == 1:
        return parts[0]
    return "(" + " && ".join(parts) + ")"


def _emit_or(spec, ctx: _EmitCtx) -> str | None:
    parts = []
    for child in spec.children:
        p = _emit_spec(child, ctx)
        if p is None:
            return None
        parts.append(p)
    if not parts:
        return "false"
    if len(parts) == 1:
        return parts[0]
    return "(" + " || ".join(parts) + ")"
