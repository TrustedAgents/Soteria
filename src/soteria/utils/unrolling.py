"""Bounded loop unrolling for Plans with SSA renaming of loop counters.

Given a (possibly cyclic) Plan and a bound *b*, produce an acyclic Plan
where every loop body appears at most *b* times.  Variables modified
inside the loop are SSA-renamed so that each iteration reads
``v__iter_{k-1}`` and writes ``v__iter_k``.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import z3

from soteria.plan.plan import Plan
from soteria.plan.transition import Transition, Var


# ───────────────────────────────────────────────────────────────────
# Public API
# ───────────────────────────────────────────────────────────────────

def unroll_loops(plan: Plan, b: int) -> Plan:
    """Return a new Plan with every loop unrolled *b* times.

    The original loop body counts as iteration 1.  *b − 1* additional
    copies are appended.  Back-edges in the last iteration are dropped,
    so the resulting plan is acyclic.

    Loop-modified variables are SSA-renamed:
      * iteration *k* reads  ``v__iter_{k-1}``
      * iteration *k* writes ``v__iter_k``

    Entry transitions into the loop header receive a bridging update
    ``v__iter_0 = v`` so that the first iteration can read the
    incoming value under its SSA name.

    Parameters
    ----------
    plan : Plan
        The original (possibly cyclic) plan.
    b : int
        Maximum number of loop iterations to keep (≥ 1).
    """
    if b < 1:
        raise ValueError("Unroll bound b must be >= 1")

    back_edges = _find_back_edges(plan)
    if not back_edges:
        return plan

    # Mutable copies of plan components
    states = dict(plan.states)
    transitions = list(plan.transitions)
    accepting = set(plan.accepting)
    halting = set(plan.halting)
    typing_ctx = {k: dict(v) for k, v in plan.typing_ctx.items()}

    for be in back_edges:
        head, tail = be.dst, be.src
        loop_body = _find_loop_body(head, tail, transitions, back_edges)

        # ── identify loop-modified variables and their sorts ──
        be_ids = {id(x) for x in back_edges}
        loop_modified: set[str] = set()
        for t in transitions:
            if t.src in loop_body and id(t) not in be_ids:
                loop_modified.update(t.update.keys())
        loop_modified.update(be.update.keys())
        # keep only variables with a known sort in the loop body
        loop_modified = {
            v for v in loop_modified
            if any(v in typing_ctx.get(s, {}) for s in loop_body)
        }

        var_sorts: dict[str, z3.SortRef] = {}
        for v in loop_modified:
            for s in loop_body:
                if v in typing_ctx.get(s, {}):
                    var_sorts[v] = typing_ctx[s][v]
                    break

        # ── save original transitions before mutation ──
        original_internal = [
            t for t in transitions
            if t.src in loop_body and t.dst in loop_body and id(t) not in be_ids
        ]
        original_exits = [
            t for t in transitions
            if t.src in loop_body and t.dst not in loop_body
        ]
        original_entries = [
            t for t in transitions
            if t.src not in loop_body and t.dst in loop_body
        ]

        # remove back-edge + all loop-body-sourced + entry transitions
        remove_ids = {id(t) for t in original_internal + original_exits + original_entries + [be]}
        transitions = [t for t in transitions if id(t) not in remove_ids]

        # ── bridge entry transitions: v → v__iter_0 ──
        for t in original_entries:
            bridge: dict[str, z3.ExprRef] = {}
            for v, sort in var_sorts.items():
                bridge[f"{v}__iter_0"] = z3.Const(v, sort)
            new_update = dict(t.update)
            new_update.update(bridge)
            transitions.append(replace(t, update=new_update))

        # ── emit each iteration ──
        for k in range(1, b + 1):
            read_idx = k - 1        # reads  v__iter_{k-1}
            write_idx = k            # writes v__iter_k
            state_suffix = "" if k == 1 else f"__iter_{k}"
            state_rename = {} if k == 1 else {s: s + state_suffix for s in loop_body}

            # create copied states for k > 1
            if k > 1:
                for s in loop_body:
                    new_name = s + state_suffix
                    states[new_name] = {}
                    if s in accepting:
                        accepting.add(new_name)
                    if s in halting:
                        halting.add(new_name)

            # ── internal transitions (SSA-renamed, state-renamed) ──
            for t in original_internal:
                new_t = _ssa_rename_transition(t, loop_modified, var_sorts, read_idx, write_idx)
                new_t = replace(
                    new_t,
                    src=state_rename.get(new_t.src, new_t.src),
                    dst=state_rename.get(new_t.dst, new_t.dst),
                )
                transitions.append(new_t)

            # ── exit transitions (keys NOT SSA-renamed — destination is outside the loop) ──
            for t in original_exits:
                new_t = _ssa_rename_transition(
                    t, loop_modified, var_sorts, read_idx, write_idx,
                    rename_keys=False,
                )
                new_t = replace(
                    new_t,
                    src=state_rename.get(new_t.src, new_t.src),
                )
                transitions.append(new_t)

            # ── connector to next iteration (former back-edge) ──
            if k < b:
                conn = _ssa_rename_transition(be, loop_modified, var_sorts, read_idx, write_idx)
                conn_src = state_rename.get(tail, tail)
                conn_dst = f"{head}__iter_{k + 1}"
                conn = replace(conn, src=conn_src, dst=conn_dst)
                transitions.append(conn)

    # ── recompute typing_ctx from the final transitions ──
    typing_ctx = _recompute_typing_ctx(
        states=states,
        transitions=transitions,
        initial_typing_ctx={s: dict(plan.typing_ctx[s]) for s in plan.initial_states if s in plan.typing_ctx},
    )

    return Plan(
        name=plan.name,
        states=states,
        concrete_initial_ctx=dict(plan.concrete_initial_ctx),
        initial_states=set(plan.initial_states),
        actions=set(plan.actions),
        contracts=dict(plan.contracts),
        transitions=transitions,
        accepting=accepting,
        halting=halting,
        tool_registry=plan.tool_registry,
        plan_registry=plan.plan_registry,
        input_constraints=dict(plan.input_constraints),
        input_names=list(plan.input_names),
        typing_ctx=typing_ctx,
        sort_ctx=dict(plan.sort_ctx),
        output_vars=dict(plan.output_vars),
        ensures=list(plan.ensures),
    )


# ───────────────────────────────────────────────────────────────────
# SSA helpers
# ───────────────────────────────────────────────────────────────────

def _ssa_rename_transition(
    t: Transition,
    loop_modified: set[str],
    var_sorts: dict[str, z3.SortRef],
    read_idx: int,
    write_idx: int,
    rename_keys: bool = True,
) -> Transition:
    """Return a copy of *t* with loop-modified variables SSA-renamed.

    * z3 references to ``v`` in guards / update-expressions / args
      are substituted with ``v__iter_{read_idx}``.
    * Update keys for ``v`` are renamed to ``v__iter_{write_idx}``
      **only when *rename_keys* is True** (should be False for exit
      transitions whose destination is outside the loop).
    """
    # z3 substitution pairs: Const("v", sort) → Const("v__iter_{read_idx}", sort)
    z3_subs: list[tuple[z3.ExprRef, z3.ExprRef]] = []
    for v, sort in var_sorts.items():
        z3_subs.append((z3.Const(v, sort), z3.Const(f"{v}__iter_{read_idx}", sort)))

    # guard
    new_guard = z3.substitute(t.guard, *z3_subs) if z3_subs else t.guard

    # update: substitute expressions, optionally rename keys
    new_update: dict[str, z3.ExprRef] = {}
    for var, expr in t.update.items():
        new_expr = z3.substitute(expr, *z3_subs) if z3_subs else expr
        if rename_keys:
            new_key = f"{var}__iter_{write_idx}" if var in loop_modified else var
        else:
            new_key = var
        new_update[new_key] = new_expr

    # args
    new_args: list[Var | z3.ExprRef] = []
    for arg in t.args:
        if isinstance(arg, Var) and arg.name in loop_modified:
            new_args.append(Var(f"{arg.name}__iter_{read_idx}"))
        elif isinstance(arg, z3.ExprRef) and z3_subs:
            new_args.append(z3.substitute(arg, *z3_subs))
        else:
            new_args.append(arg)

    new_raw_args: list[Var | object] = []
    for arg in t.raw_args:
        if isinstance(arg, Var) and arg.name in loop_modified:
            new_raw_args.append(Var(f"{arg.name}__iter_{read_idx}"))
        else:
            new_raw_args.append(arg)

    return Transition(
        src=t.src,
        dst=t.dst,
        action=t.action,
        args=tuple(new_args),
        raw_args=tuple(new_raw_args),
        return_type=t.return_type,
        contract=t.contract,
        guard=new_guard,
        update=new_update,
        is_sub_plan=t.is_sub_plan,
        sub_plan_name=t.sub_plan_name,
        invoke_outcome=t.invoke_outcome,
        sub_plan_output_bindings=t.sub_plan_output_bindings,
        llm_eval_spec=t.llm_eval_spec,
        foreach_spec=t.foreach_spec,
    )


# ───────────────────────────────────────────────────────────────────
# Typing-context recomputation
# ───────────────────────────────────────────────────────────────────

def _recompute_typing_ctx(
    states: dict[str, dict],
    transitions: list[Transition],
    initial_typing_ctx: dict[str, dict[str, z3.SortRef]],
) -> dict[str, dict[str, z3.SortRef]]:
    """Derive ``typing_ctx`` from transitions by propagating variable sorts.

    Mirrors what ``populate_value_summaries`` will compute: for each state,
    determine which variables appear (via carry-forward, update, or result)
    and record their declared sorts.

    Parameters
    ----------
    states : dict
        All state labels (keys only are used).
    transitions : list[Transition]
        The final set of transitions after unrolling.
    initial_typing_ctx : dict
        typing_ctx for initial states (seeded from the original plan).
    """
    typing_ctx: dict[str, dict[str, z3.SortRef]] = {s: {} for s in states}

    # Seed initial states
    for label, ctx in initial_typing_ctx.items():
        if label in typing_ctx:
            typing_ctx[label] = dict(ctx)

    # Seed result-var sorts and update-var sorts for each transition destination
    for t in transitions:
        dst_ctx = typing_ctx.setdefault(t.dst, {})
        # result variable
        dst_ctx.setdefault(t.result_var_name(), t.return_type)
        # update variables — sort comes from the z3 update expression
        for var, expr in t.update.items():
            if var not in dst_ctx and isinstance(expr, z3.ExprRef):
                dst_ctx[var] = expr.sort()

    # Propagate carried-forward sorts until fixpoint
    changed = True
    while changed:
        changed = False
        for t in transitions:
            src_ctx = typing_ctx.setdefault(t.src, {})
            dst_ctx = typing_ctx.setdefault(t.dst, {})
            for var, sort in src_ctx.items():
                if var not in t.update and var not in dst_ctx:
                    dst_ctx[var] = sort
                    changed = True

    return typing_ctx


# ───────────────────────────────────────────────────────────────────
# Graph helpers
# ───────────────────────────────────────────────────────────────────

def _find_back_edges(plan: Plan) -> list[Transition]:
    """Identify back-edges (cycle-creating transitions) via DFS."""
    visited: set[str] = set()
    on_stack: set[str] = set()
    back_edges: list[Transition] = []

    adj: dict[str, list[Transition]] = {}
    for t in plan.transitions:
        adj.setdefault(t.src, []).append(t)

    def dfs(node: str) -> None:
        visited.add(node)
        on_stack.add(node)
        for t in adj.get(node, []):
            if t.dst in on_stack:
                back_edges.append(t)
            elif t.dst not in visited:
                dfs(t.dst)
        on_stack.remove(node)

    for init in plan.initial_states:
        if init not in visited:
            dfs(init)

    return back_edges


def _find_loop_body(
    head: str,
    tail: str,
    transitions: list[Transition],
    back_edges: list[Transition],
) -> set[str]:
    """Return the set of states forming the loop between *head* and *tail*.

    Computed as the intersection of forward-reachability from *head* and
    backward-reachability from *tail*, ignoring back-edge transitions.
    """
    be_ids = {id(be) for be in back_edges}

    fwd_adj: dict[str, set[str]] = {}
    bwd_adj: dict[str, set[str]] = {}
    for t in transitions:
        if id(t) in be_ids:
            continue
        fwd_adj.setdefault(t.src, set()).add(t.dst)
        bwd_adj.setdefault(t.dst, set()).add(t.src)

    def reachable(start: str, adj: dict[str, set[str]]) -> set[str]:
        seen: set[str] = set()
        stack = [start]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            for succ in adj.get(n, ()):
                stack.append(succ)
        return seen

    fwd_reach = reachable(head, fwd_adj)
    bwd_reach = reachable(tail, bwd_adj)
    return (fwd_reach & bwd_reach) | {head, tail}
