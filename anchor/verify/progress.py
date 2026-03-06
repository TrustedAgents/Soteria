"""
Well-formedness conditions for plans.

A plan G is well-formed if:
  (1) Every reachable state can reach an accepting state.
  (2) At any non-accepting state, at least one outgoing guard is satisfiable.
  (3) For any transition τ = (q, φ, q', f, v̄),
      φ(q) ⇒ Pre_f([q]v̄) is valid under the state constraints.
"""

import z3

from anchor.plan.plan import Plan
from anchor.plan.transition import Var


def structurally_reach(plan: Plan) -> bool:
    """(1) Every reachable state from an initial state can reach an accepting state."""

    # Forward reachability from initial states
    forward: set[str] = set()
    stack = list(plan.initial_states)
    while stack:
        s = stack.pop()
        if s in forward:
            continue
        forward.add(s)
        for t in plan.transitions_from(s):
            if t.dst not in forward:
                stack.append(t.dst)

    # Backward reachability from accepting states
    backward: set[str] = set()
    stack = list(plan.accepting)
    while stack:
        s = stack.pop()
        if s in backward:
            continue
        backward.add(s)
        for t in plan.transitions_to(s):
            if t.src not in backward:
                stack.append(t.src)

    # Every forward-reachable state must be backward-reachable
    return forward <= backward


def guard_feasible(plan: Plan) -> tuple[bool, str]:
    """(2) At every non-accepting state, the disjunction of outgoing guards is satisfiable.

    Returns (True, "") if feasible, or (False, diagnostic) if not.
    """
    plan.populate_value_summaries()
    solver = z3.Solver()
    for s in plan.states:
        if s in plan.accepting:
            continue
        outgoing = plan.transitions_from(s)
        if not outgoing:
            return False, (
                f"Non-accepting state {s!r} has no outgoing transitions"
            )
        solver.push()
        # Assert state context constraints
        for val in plan.states[s].values():
            solver.add(val)
        solver.add(z3.Or(*[t.guard for t in outgoing]))
        if solver.check() == z3.unsat:
            solver.pop()
            return False, (
                f"Guard infeasible at state {s!r}; "
                f"context: {plan.states[s]}; "
                f"guards: {[t.guard for t in outgoing]}"
            )
        solver.pop()
    return True, ""


def precondition_feasible(plan: Plan) -> tuple[bool, str]:
    """(3) For each transition, φ(q) ⇒ Pre_f([q]v̄) is valid under state constraints.

    Checks: state_context ∧ φ ∧ ¬Pre_f is UNSAT (i.e., the implication is valid).
    Returns (True, "") if all pass, or (False, diagnostic) if not.
    """
    plan.populate_value_summaries()
    solver = z3.Solver()
    for s in plan.states:
        outgoing = plan.transitions_from(s)
        if not outgoing:
            continue
        solver.push()
        # Assert state context constraints
        for val in plan.states[s].values():
            solver.add(val)
        for t in outgoing:
            contract = plan.contracts.get(t.action)
            if contract is None:
                continue
            # Build substitution: contract params → z3 vars for Var args
            subs = []
            for i, arg in enumerate(t.args):
                if i >= len(contract.params):
                    break
                param = contract.params[i]
                if isinstance(arg, Var):
                    subs.append((param, arg.to_z3(param.sort())))
                else:
                    subs.append((param, _val_to_z3(arg, param.sort())))
            pre_subst = z3.substitute(contract.pre, *subs) if subs else contract.pre
            # Check: state_context ∧ guard ∧ ¬pre is UNSAT
            solver.push()
            solver.add(t.guard)
            solver.add(z3.Not(pre_subst))
            if solver.check() == z3.sat:
                solver.pop()
                solver.pop()
                return False, (
                    f"Precondition may fail for transition "
                    f"({t.src} → {t.dst}, action={t.action!r}); "
                    f"context: {plan.states[s]}; "
                    f"guard: {t.guard}; pre: {pre_subst}"
                )
            solver.pop()
        solver.pop()
    return True, ""


def _val_to_z3(val, sort: z3.SortRef) -> z3.ExprRef:
    """Convert a Python literal value to a z3 expression."""
    if isinstance(val, bool):
        return z3.BoolVal(val)
    if isinstance(val, int) and sort == z3.IntSort():
        return z3.IntVal(val)
    if isinstance(val, float) and sort == z3.RealSort():
        return z3.RealVal(val)
    if isinstance(val, str) and sort == z3.StringSort():
        return z3.StringVal(val)
    if isinstance(val, list) and sort.kind() == z3.Z3_ARRAY_SORT:
        arr = z3.K(sort.domain(), _default_z3(sort.range()))
        for i, elem in enumerate(val):
            arr = z3.Store(arr, z3.IntVal(i), _val_to_z3(elem, sort.range()))
        return arr
    if isinstance(val, dict) and sort.kind() == z3.Z3_ARRAY_SORT:
        arr = z3.K(sort.domain(), _default_z3(sort.range()))
        for k, v in val.items():
            arr = z3.Store(arr, _val_to_z3(k, sort.domain()), _val_to_z3(v, sort.range()))
        return arr
    return z3.Const(str(val), sort)


def _default_z3(sort: z3.SortRef) -> z3.ExprRef:
    """Return a default z3 value for the given sort (used for constant arrays)."""
    if sort == z3.IntSort():
        return z3.IntVal(0)
    if sort == z3.BoolSort():
        return z3.BoolVal(False)
    if sort == z3.RealSort():
        return z3.RealVal(0)
    if sort == z3.StringSort():
        return z3.StringVal("")
    return z3.Const("_default", sort)
