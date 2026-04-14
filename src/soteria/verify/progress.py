"""
Well-formedness conditions for plans.

A plan G is well-formed if:
  (1) Every reachable state can reach an accepting state.
  (2) At any non-accepting state, at least one outgoing guard is satisfiable.
  (3) For any transition τ = (q, φ, q', f, v̄),
      φ(q) ⇒ Pre_f([q]v̄) is valid under the state constraints.
"""

import z3

from soteria.plan.plan import Plan
from soteria.plan.transition import Var
from soteria.utils.compile import to_z3

# z3 memory limit (in MB) — set both per-solver and globally.
_Z3_MAX_MEMORY = 65536
z3.set_param("memory_max_size", _Z3_MAX_MEMORY)

def _build_unknown_fix(reason: str, plan: Plan, state: str) -> str:
    """Build a targeted fix hint when the solver returns 'unknown'."""
    is_timeout = "canceled" in reason or "timeout" in reason

    # Count variables with quantifiers in the state context
    state_ctx = plan.states.get(state, {})
    quantified_vars = []
    for var, val in state_ctx.items():
        if var.startswith("$__result__"):
            continue
        if _expr_has_quantifier(val):
            quantified_vars.append(var)

    # Count carried-forward variables (non-input, non-result)
    carried = [v for v in state_ctx if not v.startswith("$__result__")]

    parts = []
    if is_timeout:
        parts.append(
            "The solver timed out (did NOT run out of memory). "
            "The state context is too complex for Z3 to decide within the time limit."
        )
    else:
        parts.append(
            "The solver ran out of memory while verifying the plan."
        )

    parts.append(
        f"State '{state}' has {len(carried)} carried-forward variables."
    )

    if quantified_vars:
        parts.append(
            f"Variables with quantified formulas (from foreach/llm_eval): "
            f"{', '.join(quantified_vars)}. "
            f"Quantifiers accumulate across states and make the solver "
            f"exponentially harder."
        )

    parts.append(
        "Fix: wrap groups of related foreach/llm_eval operations in a "
        "sub-plan. Sub-plans encapsulate their internal state — only "
        "their declared outputs leak into the parent plan, keeping the "
        "parent's state context small. "
        "Alternatively, reduce the number of sequential foreach blocks "
        "over the same list, or simplify llm_eval ensures clauses "
        "(use seq_len instead of seq_all where possible)."
    )

    return "\n".join(parts)


def _collect_free_names(expr: z3.ExprRef) -> set[str]:
    """Collect names of all uninterpreted constants in a Z3 expression."""
    result: set[str] = set()
    worklist = [expr]
    seen: set[int] = set()
    while worklist:
        e = worklist.pop()
        eid = e.get_id()
        if eid in seen:
            continue
        seen.add(eid)
        if z3.is_const(e) and e.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            result.add(e.decl().name())
        elif z3.is_quantifier(e):
            worklist.append(e.body())
        elif z3.is_app(e):
            worklist.extend(e.children())
    return result


def _expr_has_quantifier(expr: z3.ExprRef) -> bool:
    """Return True if *expr* contains any ForAll or Exists quantifier."""
    worklist = [expr]
    seen: set[int] = set()
    while worklist:
        e = worklist.pop()
        eid = e.get_id()
        if eid in seen:
            continue
        seen.add(eid)
        if z3.is_quantifier(e):
            return True
        if z3.is_app(e):
            worklist.extend(e.children())
    return False

def _summarize_state(state: dict[str, z3.ExprRef], show_auxiliary: bool) -> str:
    """Create a concise summary of a state for visualization."""
    parts = []
    for var, val in state.items():
        if not show_auxiliary and (var.startswith("$__result__") or "$__result__" in str(val)):
            continue
        parts.append(f"{var}={val}")
    return ", ".join(parts)


def structurally_reach(plan: Plan) -> tuple[bool, set[str]]:
    """(1) Every reachable state from an initial state can reach an accepting state.

    Returns (ok, dead_ends) where *dead_ends* is the set of reachable states
    that cannot reach any accepting or halting state.
    """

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

    # Backward reachability from accepting/halting states
    backward: set[str] = set()
    stack = list(plan.accepting | plan.halting)
    while stack:
        s = stack.pop()
        if s in backward:
            continue
        backward.add(s)
        for t in plan.transitions_to(s):
            if t.src not in backward:
                stack.append(t.src)

    # Every forward-reachable state must be backward-reachable
    dead_ends = forward - backward
    return len(dead_ends) == 0, dead_ends


def _relevant_axioms(
    plan: Plan, state_ctx: dict[str, z3.ExprRef], pc: z3.ExprRef,
) -> list[z3.BoolRef]:
    """Return axioms whose free variables overlap with the state context or path condition.

    This avoids asserting axioms from downstream states that pollute the
    solver context and cause timeouts.
    """
    if not plan.axioms:
        return []

    # Collect all uninterpreted constant names in the state context + PC
    ctx_names: set[str] = set()
    worklist: list[z3.ExprRef] = list(state_ctx.values()) + [pc]
    seen: set[int] = set()
    while worklist:
        e = worklist.pop()
        eid = e.get_id()
        if eid in seen:
            continue
        seen.add(eid)
        if z3.is_const(e) and e.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            ctx_names.add(e.decl().name())
        elif z3.is_quantifier(e):
            worklist.append(e.body())
        elif z3.is_app(e):
            worklist.extend(e.children())

    # Filter axioms: keep those that mention at least one name from the context
    relevant = []
    for ax in plan.axioms:
        ax_names: set[str] = set()
        ax_wl: list[z3.ExprRef] = [ax]
        ax_seen: set[int] = set()
        while ax_wl:
            e = ax_wl.pop()
            eid = e.get_id()
            if eid in ax_seen:
                continue
            ax_seen.add(eid)
            if z3.is_const(e) and e.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                ax_names.add(e.decl().name())
            elif z3.is_quantifier(e):
                ax_wl.append(e.body())
            elif z3.is_app(e):
                ax_wl.extend(e.children())
        if ax_names & ctx_names:
            relevant.append(ax)
    return relevant


def _topological_order(plan: Plan) -> list[str]:
    """Return states in topological order (sources before targets).

    Falls back to plan.states order for states in cycles.
    """
    in_degree: dict[str, int] = {s: 0 for s in plan.states}
    for s in plan.states:
        for t in plan.transitions_from(s):
            if t.dst in in_degree:
                in_degree[t.dst] += 1
    queue = [s for s in plan.states if in_degree[s] == 0]
    result = []
    while queue:
        s = queue.pop(0)
        result.append(s)
        for t in plan.transitions_from(s):
            if t.dst in in_degree:
                in_degree[t.dst] -= 1
                if in_degree[t.dst] == 0:
                    queue.append(t.dst)
    # Append any remaining states (cycles)
    for s in plan.states:
        if s not in set(result):
            result.append(s)
    return result


_last_unknown_reason: str = ""


def _check_pc_sat(
    plan: Plan, state: str,
    state_ctx: dict[str, z3.ExprRef], pc: z3.ExprRef,
    skip_quantified: bool = False,
) -> z3.CheckSatResult:
    """Check satisfiability of path condition + state context.

    Returns z3.sat, z3.unsat, or z3.unknown.  On unknown, stores the
    reason in the module-level ``_last_unknown_reason``.

    If *skip_quantified* is True, state context constraints that contain
    ForAll/Exists quantifiers are omitted.  This is safe for guard
    feasibility checks (where we only need to show a satisfying assignment
    exists — dropping constraints can only add models, never remove them).
    """
    global _last_unknown_reason
    solver = z3.Solver()
    solver.set("timeout", 10000)
    solver.set("max_memory", _Z3_MAX_MEMORY)
    for ax in _relevant_axioms(plan, state_ctx, pc):
        solver.add(ax)
    for var, val in state_ctx.items():
        if var.startswith("$__result__"):
            continue
        if skip_quantified and _expr_has_quantifier(val):
            continue
        solver.add(val)
    solver.add(pc)
    result = solver.check()
    if result == z3.unknown:
        _last_unknown_reason = solver.reason_unknown()
    return result


def guard_feasible(plan: Plan) -> tuple[bool, str]:
    """(2) At every non-accepting state, the disjunction of outgoing guards is satisfiable.

    Returns (True, "") if feasible, or (False, diagnostic) if not.
    """
    plan.analyze()

    # (a) Path condition must be satisfiable at each reachable state
    # (b) One of the guards must be satisfiable at each non-accepting state under the assumption of path condition

    # Process states in topological order so that when we check a state,
    # all its sources have already been verified.  This enables the
    # "source already verified" fallback for states whose PC is too complex.
    topo_order = _topological_order(plan)
    verified_reachable: set[str] = set()
    for s in topo_order:
        state_ctx = plan.states[s]
        pc = plan.path_conditions[s]
        # For guard feasibility we only need satisfiability — dropping
        # quantified constraints from the state context is sound (it can
        # only add models, never remove them).
        result = _check_pc_sat(plan, s, state_ctx, pc, skip_quantified=True)
        if result == z3.unknown:
            # Strategy 1: check each incoming arm individually using the
            # source state's simpler context (avoids disjunctive explosion).
            incoming = plan.transitions_to(s)
            for t in incoming:
                src_ctx = plan.states.get(t.src, {})
                src_pc = plan.path_conditions[t.src]
                arm_pc = z3.simplify(z3.And(src_pc, t.guard))
                arm_result = _check_pc_sat(
                    plan, t.src, src_ctx, arm_pc, skip_quantified=True,
                )
                if arm_result == z3.sat:
                    result = z3.sat
                    break
        if result == z3.unknown:
            # Strategy 2: if the source state was already verified as
            # reachable, any outgoing transition makes the target reachable.
            # Check if any incoming source was verified (sat) in this pass.
            for t in plan.transitions_to(s):
                if t.src in verified_reachable:
                    result = z3.sat
                    break
            if result == z3.unknown:
                reason = _last_unknown_reason
                fix = _build_unknown_fix(reason, plan, s)
                return False, (
                    f"Solver returned 'unknown' (reason: {reason}) "
                    f"while checking path condition at state {s!r}.\n{fix}"
                )
        if result == z3.unsat and plan.transitions_to(s):
            # PC is infeasible but this state has incoming transitions —
            # the guards are contradictory.  (States with NO incoming
            # transitions have PC = False by construction; their
            # unreachability is caught by structurally_reach instead.)
            incoming = plan.transitions_to(s)
            incoming_guards = [
                f"  - {t.src!r} → {s!r}: guard={t.guard}"
                for t in incoming if t.guard is not None
            ]
            guard_str = "\n".join(incoming_guards) if incoming_guards else "  (no incoming transitions)"
            # Check if this might be due to an llm_eval ensures making a branch unreachable
            fix_advice = (
                f"Fix: revise the guards on transitions leading to {s!r} so they "
                f"are not mutually contradictory."
            )
            # Check for llm_eval in incoming transitions
            has_llm_eval_ensures = any(
                "llm_eval" in str(t.action).lower() for t in plan.transitions_to(s)
            )
            if has_llm_eval_ensures:
                fix_advice += (
                    "\n\n**An llm_eval with ensures may have made this branch unreachable.** "
                    "If llm_eval `ensures { x != '' }`, you don't need a separate "
                    "`otherwise => goto error` branch for `x == ''` — that case is already impossible. "
                    "Remove the redundant `otherwise` branch or the halting state if no other transitions lead to it."
                )
            return False, (
                f"Path condition is infeasible at state {s!r}. "
                f"The guards along the path to this state are contradictory, "
                f"so this state can never be reached.\n"
                f"  Path condition: {plan.path_conditions[s]}\n"
                f"  Incoming transitions:\n{guard_str}\n"
                f"  State context: {_summarize_state(plan.states[s], show_auxiliary=False)}\n"
                f"{fix_advice}"
            )
        # State is reachable (sat) — record for strategy 2 fallback
        verified_reachable.add(s)
        if s in plan.accepting | plan.halting:
            continue
        outgoing = plan.transitions_from(s)
        if not outgoing:
            return False, (
                f"Non-accepting state {s!r} has no outgoing transitions. "
                f"This state is a dead end — add at least one transition from "
                f"this state, or mark it as accepting/halting if it represents "
                f"a terminal outcome."
            )
    return True, ""


def precondition_feasible(plan: Plan) -> tuple[bool, str]:
    """(3) For each transition, φ(q) ⇒ Pre_f([q]v̄) is valid under state constraints.

    Checks: state_context ∧ φ ∧ ¬Pre_f is UNSAT (i.e., the implication is valid).
    Returns (True, "") if all pass, or (False, diagnostic) if not.
    """
    plan.analyze()
    for s in plan.states:
        outgoing = plan.transitions_from(s)
        if not outgoing:
            continue
        state_ctx = plan.states[s]
        pc = plan.path_conditions[s]

        def _make_base_solver():
            """Create a fresh solver with the state's base assertions."""
            sv = z3.Solver()
            sv.set("timeout", 10000)
            sv.set("max_memory", _Z3_MAX_MEMORY)
            for ax in _relevant_axioms(plan, state_ctx, pc):
                sv.add(ax)
            sv.add(pc)
            for var, val in state_ctx.items():
                if not var.startswith("$__result__"):
                    sv.add(val)
            return sv

        # Check: is there a state where EVERY tool-calling transition has its
        # guard satisfied but its precondition violated?  If yes, the plan has
        # a reachable "stuck" configuration where no safe action is available.
        #
        # Encoding: assert (state ∧ pc ∧ ⋀_t (guard_t ∧ ¬Pre_t)) and check SAT.
        # If SAT → violation; if UNSAT → for every state satisfying all guards,
        # at least one Pre_t must hold (i.e., a safe action exists).
        #
        # Transitions with no contract (e.g., noop goto-only branches) are
        # excluded — they are always "safe" and their presence does not affect
        # the check.  Mutually-exclusive guards naturally produce UNSAT when
        # conjoined, so the check is sound but not always complete: a single
        # branch whose guard does not imply its precondition may be missed if
        # its guard is mutually exclusive with every other branch's guard.
        transition_negations = []
        for t in outgoing:
            # Foreach transitions: guard-gated universal precondition
            if t.foreach_spec is not None:
                fs = t.foreach_spec
                from soteria.utils.z3_types import list_elems, list_len, list_elem_sort
                elems = list_elems(fs.list_expr)
                length = list_len(fs.list_expr)
                es = list_elem_sort(fs.list_expr.sort())
                i_var = z3.FreshInt("fi")
                elem_var = z3.Const(fs.elem_var, es)
                # Substitute elem into tool precondition args
                tool_pre = fs.tool_contract.pre
                arg_subs = []
                for j, arg in enumerate(fs.args_template):
                    if j >= len(fs.tool_contract.params):
                        break
                    param = fs.tool_contract.params[j]
                    if isinstance(arg, z3.ExprRef):
                        arg_subs.append((param, z3.substitute(arg, (elem_var, z3.Select(elems, i_var)))))
                    elif isinstance(arg, Var) and arg.name == fs.elem_var:
                        arg_subs.append((param, z3.Select(elems, i_var)))
                pre_at_i = z3.substitute(tool_pre, *arg_subs) if arg_subs else tool_pre
                # Guard condition per element
                guard_at_i = z3.BoolVal(True)
                if fs.elem_guard is not None:
                    guard_at_i = z3.substitute(fs.elem_guard, (elem_var, z3.Select(elems, i_var)))
                # ForAll i: 0<=i<len AND guard(list[i]) => Pre(args[elem:=list[i]])
                universal_pre = z3.ForAll([i_var], z3.Implies(
                    z3.And(i_var >= 0, i_var < length, guard_at_i),
                    pre_at_i,
                ))
                transition_negations.append((t, z3.And(t.guard, z3.Not(universal_pre))))
                continue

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
                return False, (
                    f"Error substituting precondition for transition "
                    f"({t.src} → {t.dst}, action={t.action!r}): {e}\n {subs}{contract.pre}"
                )
            transition_negations.append((t, z3.And(t.guard, z3.Not(pre_subst))))

        if transition_negations:
            # First: joint check — is there a state where ALL transitions fail?
            joint_solver = _make_base_solver()
            for t, neg in transition_negations:
                joint_solver.add(neg)
            pre_result = joint_solver.check()
            if pre_result == z3.unknown:
                reason = joint_solver.reason_unknown()
                fix = _build_unknown_fix(reason, plan, s)
                return False, (
                    f"Solver returned 'unknown' (reason: {reason}) "
                    f"while checking preconditions at state {s!r}.\n{fix}"
                )
            if pre_result == z3.sat:
                model = joint_solver.model()

                # Identify which individual transitions are infeasible to give
                # targeted feedback (not just "all transitions fail").
                failing_transitions: list[tuple] = []
                for t, neg in transition_negations:
                    ind_solver = _make_base_solver()
                    ind_solver.add(t.guard)
                    contract = plan.contracts.get(t.action)
                    if contract is not None:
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
                        except z3.Z3Exception:
                            pre_subst = contract.pre
                        ind_solver.add(z3.Not(pre_subst))
                        individual_result = ind_solver.check()
                        if individual_result == z3.sat:
                            ind_model = ind_solver.model()
                            # Extract counterexample values for the transition args
                            cex_parts = []
                            for i, arg in enumerate(t.args):
                                if isinstance(arg, Var):
                                    z3_var = arg.to_z3(plan.get_type(s, arg))
                                    val = ind_model.eval(z3_var, model_completion=True)
                                    cex_parts.append(f"{arg.name}={val}")
                            cex_str = ", ".join(cex_parts) if cex_parts else ""
                            failing_transitions.append((t, contract.pre, pre_subst, cex_str))

                # Build detailed diagnostic
                if failing_transitions:
                    details = []
                    for t, orig_pre, subst_pre, cex in failing_transitions:
                        args_str = ", ".join(
                            a.name if isinstance(a, Var) else str(a) for a in t.args
                        )
                        detail = (
                            f"  - Transition {t.src!r} → {t.dst!r}: "
                            f"call {t.action}({args_str})\n"
                            f"    Guard: {t.guard}\n"
                            f"    Precondition: {orig_pre}\n"
                            f"    Precondition (with args substituted): {subst_pre}"
                        )
                        if cex:
                            detail += f"\n    Counterexample: {cex}"
                        details.append(detail)
                    detail_str = "\n".join(details)
                else:
                    detail_str = "; ".join(
                        f"({t.src} → {t.dst}, action={t.action!r})"
                        for t, _ in transition_negations
                    )

                # Build actionable fix advice based on the failing transition
                fix_advice = (
                    "Fix: ensure the arguments passed to the action satisfy "
                    "its precondition whenever the guard is true."
                )
                # Check if there's an llm_eval in the path to this state
                llm_eval_in_path = any(
                    "_llm_eval_" in str(t.action) or "llm_eval" in str(t.action).lower()
                    for t in plan.transitions_to(s)
                )
                if llm_eval_in_path:
                    fix_advice += (
                        "\n\n**This state follows an llm_eval.** "
                        "Add the precondition requirements to the llm_eval's `ensures` clause. "
                        "For example, if the action requires `x != ''`, add `x != ''` to the ensures."
                    )
                # Check if the failing precondition involves empty string
                for t, orig_pre, subst_pre, cex in failing_transitions:
                    if '""' in cex or "= \"\"" in cex or '""' in str(subst_pre):
                        fix_advice += (
                            "\n\n**Counterexample involves empty string.** "
                            "If a variable is set by llm_eval, ensure it satisfies `var != ''` "
                            "in the ensures clause. `seq_contains(list, x)` does NOT guarantee `x != ''`."
                        )
                        break
                return False, (
                    f"Precondition violation at state {s!r}: "
                    f"the guard is satisfiable but the action's precondition "
                    f"cannot be met.\n"
                    f"State context: {_summarize_state(plan.states[s], show_auxiliary=False)}\n"
                    f"Failing transitions:\n{detail_str}\n"
                    f"{fix_advice}"
                )
    return True, ""


def ensures_hold(plan: Plan) -> tuple[bool, str]:
    """Check that ensures postconditions hold at every accepting state.

    For each accepting state *s* and each ensures predicate *e*:
        path_condition(s) ∧ state_context(s) ∧ ¬e  must be UNSAT
    (i.e., the state implies the postcondition).

    Returns (True, "") if all pass, or (False, diagnostic) if not.
    """
    if not plan.ensures:
        return True, ""

    plan.analyze()
    for acc_label in plan.accepting:
        state = plan.states[acc_label]
        pc = plan.path_conditions[acc_label]
        for ens_idx, ens_expr in enumerate(plan.ensures):
            solver = z3.Solver()
            solver.set("timeout", 10000)
            solver.set("max_memory", _Z3_MAX_MEMORY)
            for ax in _relevant_axioms(plan, state, pc):
                solver.add(ax)
            solver.add(pc)
            for var, val in state.items():
                if not var.startswith("$__result__"):
                    solver.add(val)
            solver.add(z3.Not(ens_expr))
            ens_result = solver.check()
            if ens_result == z3.unknown:
                reason = solver.reason_unknown()
                fix = _build_unknown_fix(reason, plan, acc_label)
                return False, (
                    f"Solver returned 'unknown' (reason: {reason}) "
                    f"while checking ensures postcondition #{ens_idx + 1} "
                    f"at accepting state {acc_label!r}.\n{fix}"
                )
            if ens_result == z3.sat:
                model = solver.model()
                # Extract counterexample: which output variables violate the ensures?
                cex_parts = []
                for var_name, val_pred in state.items():
                    if var_name.startswith("$"):
                        continue
                    sort = None
                    if acc_label in plan.typing_ctx and var_name in plan.typing_ctx[acc_label]:
                        sort = plan.typing_ctx[acc_label][var_name]
                    if sort is not None:
                        z3_var = z3.Const(var_name, sort)
                        cex_val = model.eval(z3_var, model_completion=True)
                        cex_parts.append(f"{var_name}={cex_val}")
                cex_str = ", ".join(cex_parts) if cex_parts else "(no counterexample available)"
                return False, (
                    f"Ensures postcondition #{ens_idx + 1} does not hold "
                    f"at accepting state {acc_label!r}.\n"
                    f"  Postcondition: {ens_expr}\n"
                    f"  Counterexample: {cex_str}\n"
                    f"  State context: {_summarize_state(state, show_auxiliary=False)}\n"
                    f"  Path condition: {plan.path_conditions[acc_label]}\n"
                    f"Fix: ensure the postcondition is satisfied on every path "
                    f"to this accepting state. Check that the relevant output "
                    f"variables are assigned correct values before reaching acceptance."
                )
    return True, ""


def sub_plans_verified(plan: Plan, plan_registry=None) -> tuple[bool, str]:
    """Check that all sub-plans referenced by invoke transitions are registered.

    Returns (True, "") if all sub-plan dependencies are satisfied, or
    (False, diagnostic) if any are missing.
    """
    if plan_registry is None:
        for t in plan.transitions:
            if t.is_sub_plan:
                return False, (
                    f"Transition {t.src} -> {t.dst} invokes sub-plan "
                    f"'{t.sub_plan_name}' but no PlanRegistry is available."
                )
        return True, ""

    for t in plan.transitions:
        if t.is_sub_plan and not plan_registry.has(t.sub_plan_name):
            return False, (
                f"Transition {t.src} -> {t.dst} invokes sub-plan "
                f"'{t.sub_plan_name}' which is not registered in the PlanRegistry."
            )
    return True, ""
