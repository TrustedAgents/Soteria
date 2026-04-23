"""Emit abstract Dafny methods from plan action contracts.

Each action in ``plan.contracts`` becomes a Dafny method with
``{:axiom}`` attribute (no body — Dafny trusts the spec).  The
contract's ``pre`` becomes ``requires`` and ``post`` becomes ``ensures``.
"""
from __future__ import annotations

import z3

from soteria.plan import Plan
from soteria.plan.transition import ActionContract
from soteria.verify.dafny.types import z3_sort_to_dafny, DeclTracker, _sanitize_dafny_id
from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext


def emit_tool_methods(plan: Plan, decls: DeclTracker) -> str:
    """Generate abstract Dafny method declarations for all tool contracts."""
    lines: list[str] = []
    ctx = ExprContext(decls=decls)

    for action_name, contract in sorted(plan.contracts.items()):
        # Skip internal actions (llm_eval, foreach, sub-plan invocations)
        if action_name.startswith("$"):
            continue

        method = _emit_one_method(action_name, contract, ctx)
        lines.append(method)
        lines.append("")

    return "\n".join(lines)


def _emit_one_method(
    action_name: str,
    contract: ActionContract,
    ctx: ExprContext,
) -> str:
    """Emit a single abstract method for one tool contract."""
    safe_name = _sanitize_dafny_id(action_name)

    # Build parameter list from contract.params
    params = []
    for p in contract.params:
        pname = _sanitize_dafny_id(p.decl().name())
        psort = z3_sort_to_dafny(p.sort(), ctx.decls)
        params.append(f"{pname}: {psort}")
    params_str = ", ".join(params)

    # Return type
    result_sort = z3_sort_to_dafny(contract.result.sort(), ctx.decls)
    result_name = "result"

    # Translate pre/post, substituting contract.result → result
    pre_str = _translate_contract_expr(contract.pre, contract, ctx)
    post_str = _translate_contract_expr(contract.post, contract, ctx)

    parts = [f"method {{:axiom}} {safe_name}({params_str})"]
    parts.append(f"  returns ({result_name}: {result_sort})")

    if not _is_trivial(contract.pre):
        # Split top-level conjuncts into separate requires clauses
        # so Dafny pinpoints the specific clause that fails.
        pre_conjuncts = _split_and(contract.pre)
        for conj in pre_conjuncts:
            conj_str = _translate_contract_expr(conj, contract, ctx)
            parts.append(f"  requires {conj_str}")
    if not _is_trivial(contract.post):
        parts.append(f"  ensures {post_str}")

    return "\n".join(parts)


def _translate_contract_expr(
    expr: z3.BoolRef,
    contract: ActionContract,
    ctx: ExprContext,
) -> str:
    """Translate a contract pre/post expression to Dafny.

    Substitutes the Z3 result constant and any ``$__result__`` references
    with a Dafny-friendly name ``result``.  Also renames contract params
    from their Z3 names (e.g. ``_p_reservation_id``) to clean Dafny names.
    """
    result_const = contract.result
    clean_result = z3.Const("result", result_const.sort())
    subst_pairs = [(result_const, clean_result)]

    # Also catch any other constants named $__result__* with the same sort
    from soteria.constants import RESULT_VAR_NAME
    for name in _collect_const_names(expr):
        if name.startswith(RESULT_VAR_NAME) and name != result_const.decl().name():
            old = z3.Const(name, result_const.sort())
            subst_pairs.append((old, clean_result))

    subst_expr = z3.substitute(expr, *subst_pairs)
    return z3_expr_to_dafny(subst_expr, ctx)


def _collect_const_names(expr: z3.ExprRef) -> set[str]:
    """Collect all constant names from a Z3 expression."""
    names: set[str] = set()
    def _walk(e: z3.ExprRef) -> None:
        if z3.is_const(e) and e.decl().arity() == 0:
            n = e.decl().name()
            if isinstance(n, str):
                names.add(n)
        elif z3.is_app(e):
            for i in range(e.num_args()):
                _walk(e.arg(i))
        elif z3.is_quantifier(e):
            _walk(e.body())
    _walk(expr)
    return names


def _is_trivial(expr: z3.BoolRef) -> bool:
    """Check if a contract clause is trivially true."""
    return z3.is_true(expr)


def _split_and(expr: z3.ExprRef) -> list[z3.ExprRef]:
    """Flatten a top-level Z3 And into individual conjuncts."""
    if z3.is_and(expr):
        result = []
        for i in range(expr.num_args()):
            result.extend(_split_and(expr.arg(i)))
        return result
    return [expr]
