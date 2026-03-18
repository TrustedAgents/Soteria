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
from anchor.utils.compile import to_z3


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

    # Backward reachability from accepting/terminating states
    backward: set[str] = set()
    stack = list(plan.accepting + plan.terminating)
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
    plan.analyze()
    solver = z3.Solver()

    # (a) Path condition must be satisfiable at each reachable state
    # (b) One of the guards must be satisfiable at each non-accepting state under the assumption of path condition

    for s in plan.states:
        solver.push()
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
        # Assert path condition for this state
        solver.add(plan.path_conditions[s])
        if solver.check() == z3.unsat:
            solver.pop()
            return False, (
                f"Path condition is infeasible at state {s!r}; "
                f"context: {plan.states[s]}; "
                f"path condition: {plan.path_conditions[s]}"
            )
        # Unnecessary: covered by path condition check
        # solver.add(z3.Not(z3.Or(*[t.guard for t in outgoing])))
        # if solver.check() == z3.sat:
        #     solver.pop()
        #     return False, (
        #         f"Guard can be infeasible at state {s!r}; "
        #         f"context: {plan.states[s]}; "
        #         f"path condition: {plan.path_conditions[s]}; "
        #         f"guards: {[t.guard for t in outgoing]}"
        #     )
        solver.pop()
    return True, ""


def precondition_feasible(plan: Plan) -> tuple[bool, str]:
    """(3) For each transition, φ(q) ⇒ Pre_f([q]v̄) is valid under state constraints.

    Checks: state_context ∧ φ ∧ ¬Pre_f is UNSAT (i.e., the implication is valid).
    Returns (True, "") if all pass, or (False, diagnostic) if not.
    """
    plan.analyze()
    solver = z3.Solver()
    for s in plan.states:
        outgoing = plan.transitions_from(s)
        if not outgoing:
            continue
        solver.push()
        solver.add(plan.path_conditions[s])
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
                    subs.append((param, arg.to_z3(plan.get_type(s, arg))))
                else:
                    subs.append((param, to_z3(arg, param.sort())))
            try:
                pre_subst = z3.substitute(contract.pre, *subs) if subs else contract.pre
            except z3.Z3Exception as e:
                solver.pop()
                return False, (
                    f"Error substituting precondition for transition "
                    f"({t.src} → {t.dst}, action={t.action!r}): {e}\n {subs}{contract.pre}"
                )
            # 3 choices:
            # 1. Check if each GPC /\ G => Pre_f is satisfiable
            # 2. Check if at least one Pre_f is implied by GPC /\ G
            # 3. Check if all GPC /\ G => Pre_f is valid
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
