"""Plan compiler and backward-compatible re-export hub.

The actual implementations live in:
- z3_types.py  — Z3 type encodings (list/dict sorts, operations, HOF UFs)
- z3_eval.py   — Z3↔Python conversion, runtime evaluation
- registry.py  — ToolRegistry, PlanRegistry
- dsl_parser.py — Plan DSL text parsing

This module contains compile_plan() and re-exports for backward compatibility.
"""

from __future__ import annotations

import inspect
import re as _re
from typing import Any, Callable, List, Dict, Literal, Optional, Tuple, Union, get_args, get_origin, get_type_hints
from types import UnionType

from loguru import logger
import z3

# Keywords and built-in function names excluded from guard variable extraction.
_GUARD_KEYWORDS: frozenset[str] = frozenset({
    "AND", "OR", "NOT", "and", "or", "not", "true", "false", "True", "False",
    "seq_len", "seq_map", "seq_fold_left", "seq_fold_lefti",
    "seq_contains", "seq_all", "seq_any", "seq_indexof",
    "seq_at", "seq_head", "seq_last", "seq_set", "seq_reverse",
    "seq_distinct", "seq_subset", "seq_mapi",
    "has_key", "dict_get", "dict_get_or", "dict_keys",
    "ite", "make_seq", "count_at_least", "count_at_most", "count_equals",
    "otherwise", "int", "str", "bool", "float",
    "__none__", "None",
})

# --- Re-exports from z3_types ------------------------------------------------
from soteria.utils.z3_types import (  # noqa: F401
    SolverWrapper, get_solver, reset_solver, reset_map_registry, protect_map_registry,
    _sanitize_sort_name,
    _list_arr_sort, list_sort, array_sort, is_list_sort, list_elem_sort,
    list_elems, list_len, list_get, list_append, list_concat,
    list_set, list_last, list_head, list_reverse, list_distinct, list_subset,
    _dict_map_sort, dict_sort, is_dict_sort, dict_key_sort, dict_val_sort,
    _dict_vals, _dict_keys, dict_get, dict_put, has_key,
    dict_remove, dict_get_or, dict_keys_subset,
    _get_list_uf, list_map, list_mapi,
    list_fold_uf, list_foldi_uf, list_count_uf, list_indexof_uf,
    _apply_z3_lambda,
)

# --- Re-exports from z3_eval -------------------------------------------------
from soteria.utils.z3_eval import (  # noqa: F401
    type_to_str, to_z3, from_z3, eval_z3, solve_for_value, check_tauto,
    make_value_for, eval_expr,
    _to_z3_option, _to_z3_tuple, _to_z3_either,
    _collect_arr_consts, _is_dt_constructor,
    _datatype_field_values,
)

# --- Re-exports from registry ------------------------------------------------
from soteria.utils.registry import (  # noqa: F401
    _BUILTIN_TYPES_MAP, _BUILTIN_PYTYPE_MAP, type_str_to_sort,
    ToolRegistry, PlanRegistry,
    tool_def_from_callable, derive_plan_contract,
)

# --- Re-exports from dsl_parser -----------------------------------------------
from soteria.utils.dsl_parser import (  # noqa: F401
    parse_plans, compile_plans, parse_plan,
)

# validate_plan_expressions is defined below in this module and exported as part of it.

# --- Direct imports for compile_plan ------------------------------------------
from soteria.utils.data_model_transformer import _type_to_sort, to_z3_datatype, _extract_fields, _is_data_model
from soteria.utils.schemas import ContractDef, ParamDef, PlanDef, SubPlanCallDef, ToolDef, TransitionDef
from soteria.utils.expr_parser import parse_expr, parse_expr_with_axioms
from soteria.utils.exceptions import IncompleteContextError
from soteria.plan.transition import AbsState, ActionContract, Transition, Val, Var
from soteria.plan import Plan


def validate_plan_expressions(
    plan_def: PlanDef,
    tool_registry: "ToolRegistry",
    plan_registry: "PlanRegistry | None" = None,
) -> list[str]:
    """Pre-validate all DSL expression strings in a PlanDef before compilation.

    Returns a list of localized error messages. An empty list means no
    detectable expression errors were found with the available type context.

    This is a best-effort pass using all declared variable types as the
    approximated context. ``IncompleteContextError`` (variable not yet
    in scope) is silently skipped — those are caught by the iterative
    compiler. Only genuine syntax and type errors are reported.
    """
    errors: list[str] = []
    custom_sorts = tool_registry.nominal_ctx

    # Check that the main plan binds all its inputs in initial_ctx.
    # Without concrete values, the executor cannot resolve Var references
    # at runtime and every transition will be blocked.
    if plan_def.name == "main" and plan_def.input_names:
        unbound = [
            v for v in plan_def.input_names
            if v not in plan_def.initial_ctx
        ]
        if unbound:
            errors.append(
                f"In plan 'main', input variable(s) {unbound} have no concrete "
                f"values in 'initial_ctx'. The main plan must provide an "
                f"initial_ctx entry for every input so the executor can resolve "
                f"variable references at runtime. String values must be "
                f"single-quoted DSL expressions, e.g. \"'PEP4E0'\"."
            )

    # Check that invoke transitions have both accepted and halted
    # branches when the invoked sub-plan declares halting states.
    # Without either branch the parent plan gets stuck when the
    # sub-plan returns that outcome.
    if plan_registry is not None:
        # Group invoke transitions by (src, plan_name, guard)
        invoke_groups: dict[tuple, set[str]] = {}
        for tdef in plan_def.transitions:
            if tdef.sub_plan_call is not None and tdef.invoke_outcome is not None:
                key = (tdef.src, tdef.sub_plan_call.plan_name, tdef.guard)
                invoke_groups.setdefault(key, set()).add(tdef.invoke_outcome)
        for (src, plan_name, guard), outcomes in invoke_groups.items():
            if plan_registry.has(plan_name):
                sub_plan = plan_registry.get_plan(plan_name)
                if sub_plan.halting:
                    guard_desc = f" (guard: {guard})" if guard else ""
                    missing = {"accepted", "halted"} - outcomes
                    for branch in sorted(missing):
                        errors.append(
                            f"In plan '{plan_def.name}', state '{src}': "
                            f"invoke {plan_name}{guard_desc} has no "
                            f"'{branch}' branch, but '{plan_name}' declares "
                            f"halting states {sorted(sub_plan.halting)}. "
                            f"Add a '{branch} => {{ ... }}' branch."
                        )

    # Build var_sorts from plan_def.variables
    var_sorts: dict[str, z3.SortRef] = {}
    for vname, vtype in plan_def.variables.items():
        try:
            if isinstance(vtype, str):
                var_sorts[vname] = type_str_to_sort(vtype, custom_sorts)
            elif vtype in custom_sorts:
                var_sorts[vname] = custom_sorts[vtype]
            else:
                var_sorts[vname] = _type_to_sort(vtype, custom_sorts)
        except (ValueError, KeyError) as exc:
            errors.append(
                f"In plan '{plan_def.name}', variable '{vname}': "
                f"unknown type '{vtype}': {exc}"
            )

    input_sort_ctx = {v: var_sorts[v] for v in plan_def.input_names if v in var_sorts}
    ensures_sort_ctx = {
        **input_sort_ctx,
        **{oname: type_str_to_sort(otype, custom_sorts)
           for oname, otype in plan_def.outputs.items()
           if isinstance(otype, str) and otype},
    }

    # Build per-tool result sort lookup
    tool_result_sorts: dict[str, z3.SortRef] = {}
    for td in tool_registry.tool_defs:
        if td.contract_def is not None:
            try:
                tool_result_sorts[td.name] = _resolve_type(
                    td.contract_def.result_type, custom_sorts
                )
            except Exception:
                pass

    def _try_parse(expr_str: str, ctx: dict, location: str) -> None:
        if not expr_str or expr_str in ("$__result__", "otherwise", "$__foreach_results__"):
            return
        try:
            parse_expr_with_axioms(expr_str, ctx, custom_sorts)
        except IncompleteContextError as exc:
            pass  # variable not yet in scope — handled by the iterative compiler
        except SyntaxError as exc:
            errors.append(f"{location}: '{expr_str}': Syntax error — {exc}")
        except z3.Z3Exception as exc:
            # Enrich type errors with available context
            avail = {k: str(v) for k, v in ctx.items() if not k.startswith("$")}
            errors.append(
                f"{location}: '{expr_str}': Type error — {exc}\n"
                f"    Variables in scope: {avail}"
            )

    # --- requires ---
    for i, req_str in enumerate(plan_def.requires):
        _try_parse(req_str, input_sort_ctx, f"In plan '{plan_def.name}' requires[{i}]")

    # --- ensures ---
    for i, ens_str in enumerate(plan_def.ensures):
        _try_parse(ens_str, ensures_sort_ctx, f"In plan '{plan_def.name}' ensures[{i}]")

    # --- transitions ---
    for tdef in plan_def.transitions:
        loc = f"In plan '{plan_def.name}' transition {tdef.src} -> {tdef.dst}"

        # Guard
        if tdef.guard and tdef.guard != "otherwise":
            _try_parse(tdef.guard, var_sorts, f"{loc} (guard)")

        # Build $__result__ context for updates
        result_ctx = dict(var_sorts)
        action = tdef.action or ""
        if action and action not in ("noop", "$llm_eval", "$foreach") and not action.startswith("__invoke__"):
            if action in tool_result_sorts:
                result_ctx["$__result__"] = tool_result_sorts[action]

        # Updates
        for var_name, expr_str in tdef.update.items():
            if expr_str and expr_str not in ("$__result__",) and not expr_str.startswith("$__result__._f_"):
                _try_parse(expr_str, result_ctx, f"{loc} (update '{var_name} = ...')")

        # LLM eval ensures
        if tdef.llm_eval_def is not None:
            ld = tdef.llm_eval_def
            llm_ctx = dict(var_sorts)
            for odef in ld.outputs:
                try:
                    llm_ctx[odef.name] = type_str_to_sort(odef.type, custom_sorts)
                except Exception:
                    pass
            if ld.ensures:
                _try_parse(ld.ensures, llm_ctx, f"{loc} (llm_eval ensures)")

        # Foreach list expr
        if tdef.foreach_def is not None:
            fd = tdef.foreach_def
            if fd.list_expr:
                _try_parse(fd.list_expr, var_sorts, f"{loc} (foreach list_expr)")

    # --- Path-sensitive variable analysis ---
    # Detect variables used in guards but potentially undefined on some paths.
    # Pass the known type names so namespaced expressions like
    # ``Type.is_ctor(x)`` or ``Type.make(...)`` don't register ``Type`` as a
    # free variable and produce spurious "may not be defined" diagnostics.
    known_type_names: set[str] = set()
    for k in custom_sorts.keys():
        if isinstance(k, str):
            known_type_names.add(k)
        else:
            name = getattr(k, "__name__", None)
            if name:
                known_type_names.add(name)
    # Also collect type names reachable from custom sorts (e.g.
    # Optional_Literal, Union3_* created by the data model transformer
    # as field types of registered domain types).
    for sort in custom_sorts.values():
        _collect_z3_type_names(sort, known_type_names)
    path_errors = _check_path_variable_definitions(plan_def, known_type_names)
    errors.extend(path_errors)

    return errors


def _collect_z3_type_names(sort: z3.SortRef, names: set[str], visited: set[str] | None = None) -> None:
    """Recursively collect Z3 datatype sort names reachable from *sort*."""
    if not isinstance(sort, z3.DatatypeSortRef):
        return
    sn = sort.name()
    if visited is None:
        visited = set()
    if sn in visited:
        return
    visited.add(sn)
    names.add(sn)
    for ci in range(sort.num_constructors()):
        ctor = sort.constructor(ci)
        for ai in range(ctor.arity()):
            _collect_z3_type_names(sort.accessor(ci, ai).range(), names, visited)


def _extract_guard_variables(
    guard_str: str,
    known_type_names: set[str] | None = None,
) -> set[str]:
    """Extract variable names referenced in a guard expression.

    Returns a set of base variable names (the root of any dotted access).
    For `user.reservations.field`, only `user` is returned since that's
    the variable that must be defined — `reservations` and `field` are
    just field accesses on the `user` object.

    Lambda parameters (e.g., `s` in `seq_any(s -> s == 'x', list)`) are
    excluded since they are locally bound, not external variables.

    Type-name references used for namespaced constructor / recognizer
    access — ``Passenger.make(...)``, ``Union3_CreditCard_GiftCard.is_mid(...)``
    — are *not* runtime variables; they're type constants resolved at
    compile time.  Callers pass their set of known type names via
    ``known_type_names`` so such identifiers are excluded and don't
    produce spurious "variable may not be defined" diagnostics.
    """
    if not guard_str or guard_str == "otherwise":
        return set()

    # Remove string literals (single- and double-quoted, with backslash
    # escapes).  Python ``repr`` can emit escaped quotes when a string
    # contains both quote styles (e.g. ``'can\'t say "hi"'``); the naive
    # ``'[^']*'`` pattern would close on the escaped apostrophe and
    # leave trailing characters interpreted as identifiers.
    no_strings = _re.sub(r"'(?:\\.|[^'\\])*'", "", guard_str)
    no_strings = _re.sub(r'"(?:\\.|[^"\\])*"', "", no_strings)

    # Lambda parameters (e.g., `s` in `s -> pred`) are locally bound.
    lambda_params = set(_re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*->', no_strings))

    # Base identifiers not preceded by a dot (excludes field access suffixes).
    base_identifiers = set(_re.findall(r'(?<![.\w])([A-Za-z_][A-Za-z0-9_]*)', no_strings))

    excluded = _GUARD_KEYWORDS | lambda_params
    if known_type_names:
        excluded = excluded | known_type_names
    return base_identifiers - excluded


def _check_path_variable_definitions(
    plan_def: PlanDef,
    known_type_names: set[str] | None = None,
) -> list[str]:
    """Check that variables used in guards are defined on all paths reaching that state.

    Performs fixed-point dataflow analysis with "must-be-defined" semantics:
    a variable is defined at a state only if ALL incoming paths assign it.

    *known_type_names* is forwarded to :func:`_extract_guard_variables` so
    type identifiers used in namespaced calls (``Type.is_ctor(x)``) are
    not misreported as undefined variables.

    Returns a list of diagnostic messages.
    """
    diagnostics: list[str] = []

    if not plan_def.transitions:
        return diagnostics

    # Build state graph
    states = set(plan_def.states)
    initial_state = plan_def.initial_state

    # Map: state -> list of incoming (src, transition) pairs
    incoming: dict[str, list[tuple[str, TransitionDef]]] = {s: [] for s in states}
    # Map: state -> list of outgoing transitions
    outgoing: dict[str, list[TransitionDef]] = {s: [] for s in states}

    for tdef in plan_def.transitions:
        if tdef.src in states:
            outgoing[tdef.src].append(tdef)
        if tdef.dst in states:
            incoming[tdef.dst].append((tdef.src, tdef))

    # Track which variables are defined at each state
    # Use "must be defined" semantics: a variable is defined only if ALL
    # incoming paths assign it.

    # Initial state: only input variables and vars with initial values
    input_vars = set(plan_def.input_names)
    initial_vars = set(plan_def.initial_ctx.keys())

    # Fixed-point: defined_at[s] = ∩ (defined_at[pred] ∪ assigned(pred→s))
    defined_at: dict[str, set[str]] = {}
    all_vars = set(plan_def.variables.keys())
    for state in states:
        defined_at[state] = (input_vars | initial_vars) if state == initial_state else set(all_vars)

    # Upper bound: each iteration shrinks at least one set; bounded by |states| × |vars|.
    changed = True
    max_iterations = len(states) * 2 + 10
    iteration = 0

    while changed and iteration < max_iterations:
        changed = False
        iteration += 1

        for state in states:
            if state == initial_state:
                continue

            preds = incoming.get(state, [])
            if not preds:
                defined_at[state] = set()
                continue

            # Compute intersection of (defined_at[pred] | vars_assigned_by_transition)
            new_defined: set[str] | None = None
            for pred_state, tdef in preds:
                pred_defined = defined_at.get(pred_state, set())
                # Add variables assigned by this transition
                assigned = set(tdef.update.keys())
                # Include foreach result variable (assigned via $__foreach_results__)
                if tdef.foreach_def is not None and tdef.foreach_def.result_var:
                    assigned.add(tdef.foreach_def.result_var)
                # Include llm_eval output variables
                if tdef.llm_eval_def is not None:
                    for odef in tdef.llm_eval_def.outputs:
                        assigned.add(odef.name)
                incoming_defined = pred_defined | assigned

                if new_defined is None:
                    new_defined = incoming_defined.copy()
                else:
                    new_defined &= incoming_defined

            if new_defined is None:
                new_defined = set()

            if new_defined != defined_at[state]:
                defined_at[state] = new_defined
                changed = True

    # Now check each guard for undefined variables
    for tdef in plan_def.transitions:
        if not tdef.guard or tdef.guard == "otherwise":
            continue

        state = tdef.src
        guard_vars = _extract_guard_variables(tdef.guard, known_type_names)
        defined = defined_at.get(state, set())

        # input_vars and initial_vars are always available — exclude from check.
        undefined = guard_vars - defined - input_vars - initial_vars

        if undefined:
            guard_display = tdef.guard_py or tdef.guard
            diagnostics.append(
                f"In plan '{plan_def.name}', state '{state}': guard '{guard_display}' "
                f"references variable(s) {sorted(undefined)} that may not be defined "
                f"on all paths reaching this state. Either:\n"
                f"  1. Initialize the variable in the 'vars' block, or\n"
                f"  2. Ensure all incoming transitions assign the variable, or\n"
                f"  3. Move the guard to a state that's only reachable after assignment."
            )

    return diagnostics


def _resolve_type(t: str | type, custom_sorts: dict[str | type, z3.SortRef]):
    if isinstance(t, str):
        return type_str_to_sort(t, custom_sorts)
    elif t in custom_sorts:
        return custom_sorts[t]
    else:
        return _type_to_sort(t, custom_sorts)


def compile_contract(
    action: str,
    contract_def: ContractDef,
    custom_sorts: dict[str | type, z3.SortRef] | None = None,
    axioms: list[z3.BoolRef] | None = None,
) -> ActionContract:
    """Compile a ContractDef (DSL strings) into an ActionContract (z3 expressions)."""
    if custom_sorts is None:
        custom_sorts = {}
    params: list[z3.ExprRef] = []
    param_env: dict[str, z3.SortRef] = {}
    for p in contract_def.params:
        sort = _resolve_type(p.type, custom_sorts)
        const = z3.Const(p.name, sort)
        params.append(const)
        param_env[p.name] = sort

    result_sort = _resolve_type(contract_def.result_type, custom_sorts)
    result = z3.Const("$__result__", result_sort)
    param_env["$__result__"] = result_sort

    pre: z3.BoolRef = z3.BoolVal(True)
    if contract_def.pre:
        pre, pre_ax = parse_expr_with_axioms(contract_def.pre, param_env, custom_sorts)
        if axioms is not None:
            axioms.extend(pre_ax)

    post: z3.BoolRef = z3.BoolVal(True)
    if contract_def.post:
        post, post_ax = parse_expr_with_axioms(contract_def.post, param_env, custom_sorts)
        if axioms is not None:
            axioms.extend(post_ax)

    return ActionContract(
        params=tuple(params),
        result=result,
        pre=pre,
        post=post,
    )


def compile_plan(
    plan_def: PlanDef,
    tool_registry: ToolRegistry,
    plan_registry: PlanRegistry | None = None,
) -> Plan:
    """Build a Plan from a PlanDef with iterative type-context propagation.

    This function starts with the initial
    state's declared variable types and iteratively propagates sort
    information along transitions, parsing DSL string expressions as each
    state's type context becomes available.  This handles plans where
    variables are introduced by updates along edges that may not be
    reachable in a single forward pass.

    Parameters
    ----------
    plan_def : PlanDef
        The plan definition (states, transitions with DSL strings, etc.).
    tool_registry : ToolRegistry
        The tool registry containing action implementations and contracts.
    """
    from soteria.plan.transition import Var as _Var

    # Work on copies of the mutable fields so the caller's PlanDef is not
    # mutated (compile_plan appends intermediate states and injects
    # auto-declared variables, making it non-idempotent otherwise).
    import dataclasses as _dataclasses
    plan_def = _dataclasses.replace(
        plan_def,
        states=list(plan_def.states),
        variables=dict(plan_def.variables),
    )

    tool_defs = tool_registry.tool_defs
    custom_sorts = tool_registry.nominal_ctx
    py_custom_sorts = tool_registry.nominal_pyty_ctx

    # Collect UF axioms generated during expression parsing.
    _plan_axioms: list[z3.BoolRef] = []

    def _parse(text: str, env, sorts) -> z3.ExprRef:
        """Parse a DSL expression and accumulate any UF axioms."""
        expr, axioms = parse_expr_with_axioms(text, env, sorts)
        _plan_axioms.extend(axioms)
        return expr

    # ------------------------------------------------------------------
    # 1. Resolve variable sorts from plan_def.variables
    # ------------------------------------------------------------------
    var_sorts: dict[str, z3.SortRef] = {}
    var_py_types: dict[str, type] = {}
    vars_by_name: dict[str, _Var] = {}
    for vname, vtype in plan_def.variables.items():
        if isinstance(vtype, str):
            var_sorts[vname] = type_str_to_sort(vtype, custom_sorts)
            if vtype in py_custom_sorts:
                var_py_types[vname] = py_custom_sorts[vtype]
            elif vtype in _BUILTIN_PYTYPE_MAP:
                var_py_types[vname] = _BUILTIN_PYTYPE_MAP[vtype]
            else:
                # Compound types (e.g. list[Order]) — resolve via the sort
                # that type_str_to_sort already produced successfully.
                var_py_types[vname] = object
        elif vtype in custom_sorts:
            var_sorts[vname] = custom_sorts[vtype]
            var_py_types[vname] = vtype
        else:
            var_sorts[vname] = _type_to_sort(vtype, custom_sorts)
            var_py_types[vname] = vtype
        vars_by_name[vname] = _Var(vname)

    # ------------------------------------------------------------------
    # 2. Compile contracts (ActionContract is frozen — do this once)
    # ------------------------------------------------------------------
    contracts: dict[str, ActionContract] = {}
    for tdef in tool_defs:
        if tdef.contract_def is not None:
            contracts[tdef.name] = compile_contract(tdef.name, tdef.contract_def, custom_sorts, axioms=_plan_axioms)

    # ------------------------------------------------------------------
    # 3. Register sub-plan contracts (if any)
    # ------------------------------------------------------------------
    if plan_registry is not None:
        for pname in plan_def.uses:
            if not plan_registry.has(pname):
                raise ValueError(
                    f"Sub-plan '{pname}' listed in 'uses' is not registered in the PlanRegistry."
                )
            action_name = f"__invoke__{pname}"
            contracts[action_name] = plan_registry.get_contract(pname)
            # Register the result sort so the expression parser can resolve
            # accessors (e.g. $__result__.field) and recognizers.
            rsort = plan_registry.get_result_sort(pname)
            if isinstance(rsort, z3.DatatypeSortRef):
                custom_sorts[rsort.name()] = rsort

    # ------------------------------------------------------------------
    # 3b. Expand invoke transitions with intermediate states
    # ------------------------------------------------------------------
    # An invoke with two outcome branches (accepted/halted) at state S
    # becomes:
    #   S --[invoke action]--> __invoke_P_at_S --[accepted guard]--> dst1
    #                                           --[halted guard]--> dst2
    expanded_tdefs: list[TransitionDef] = []
    # Group invoke transitions by (src, plan_name, guard) so that multiple
    # invocations of the same sub-plan from the same state get separate
    # intermediate states and result variables.
    invoke_groups: list[tuple[str, str, list[TransitionDef]]] = []
    _seen_keys: dict[tuple, int] = {}

    for tdef in plan_def.transitions:
        if tdef.sub_plan_call is not None:
            key = (tdef.src, tdef.sub_plan_call.plan_name, tdef.guard)
            if key not in _seen_keys:
                _seen_keys[key] = len(invoke_groups)
                invoke_groups.append((tdef.src, tdef.sub_plan_call.plan_name, []))
            invoke_groups[_seen_keys[key]][2].append(tdef)
        else:
            expanded_tdefs.append(tdef)

    numbering = 0

    for src, pname, branches in invoke_groups:
        numbering += 1
        if pname not in plan_def.uses:
            raise ValueError(f"Sub-plan '{pname}' used in transitions from state '{src}' is not listed in the plan's 'uses' section."
                             f"Fix: if {pname} is given, add '{pname}' to the 'uses' list at the top of the plan definition. Otherwise define {pname} first.")
        action_name = f"__invoke_{numbering}_{pname}"
        if action_name not in contracts:
            contracts[action_name] = plan_registry.get_contract(pname)

        # Arity check: invoke arguments must match sub-plan input count
        invoke_args = branches[0].args
        expected_arity = len(contracts[action_name].params)
        if len(invoke_args) != expected_arity:
            sub_plan = plan_registry.get_plan(pname)
            input_names = list(sub_plan.input_names) if sub_plan.input_names else list(sub_plan.concrete_initial_ctx.keys())
            arg_strs = [a["name"] if isinstance(a, dict) and "name" in a else str(a) for a in invoke_args]
            raise ValueError(
                f"Arity mismatch in invoke {pname} at state '{src}': "
                f"sub-plan expects {expected_arity} inputs "
                f"({', '.join(input_names)}) but got {len(invoke_args)} "
                f"arguments ({', '.join(arg_strs)}). "
                f"Fix: the correct signature is "
                f"invoke {pname}({', '.join(input_names)}). "
                f"Pass exactly {expected_arity} arguments matching this signature."
            )

        if len(branches) == 1 and branches[0].invoke_outcome == "accepted" and (
            plan_registry is None or not plan_registry.has_halting(pname)
        ):
            # Single-outcome (no halting): use the branch directly, no intermediate state
            expanded_tdefs.append(branches[0])
        else:
            # Multi-outcome: introduce intermediate state
            intermediate = f"__invoke_{pname}_at_{src}_{numbering}"
            plan_def.states.append(intermediate)

            # Use a variable unique to this invocation site to carry the
            # invoke result (since $__result__ is transition-local).
            invoke_result_var = f"__invoke_result_{pname}_at_{src}_{numbering}"
            # Declare it as a plan variable so the type system knows about it.
            if invoke_result_var not in var_sorts:
                result_sort = plan_registry.get_result_sort(pname)
                sort_name = result_sort.name() if isinstance(result_sort, z3.DatatypeSortRef) else str(result_sort)
                plan_def.variables[invoke_result_var] = sort_name
                var_sorts[invoke_result_var] = result_sort
                vars_by_name[invoke_result_var] = _Var(invoke_result_var)

            # First transition: src -> intermediate (fires the invoke action)
            first_branch = branches[0]
            expanded_tdefs.append(TransitionDef(
                src=src,
                dst=intermediate,
                action=action_name,
                args=first_branch.args,
                guard=first_branch.guard,
                update={invoke_result_var: "$__result__"},
                sub_plan_call=first_branch.sub_plan_call,
                invoke_outcome=None,  # This is the call transition, not an outcome
            ))

            # Outcome transitions from intermediate state
            for branch in branches:
                if branch.invoke_outcome == "accepted":
                    # Guard: is_accepted(invoke_result_var)
                    update = dict(branch.update)
                    if branch.invoke_output_bindings:
                        sub_plan = plan_registry.get_plan(pname)
                        out_names = list(sub_plan.output_vars.keys())
                        out_sorts = list(sub_plan.output_vars.values())
                        # Build binding→field-expression map for substitution.
                        binding_field_map: dict[str, str] = {}
                        for i, binding in enumerate(branch.invoke_output_bindings):
                            if i < len(out_names):
                                field_expr = f"{invoke_result_var}.{out_names[i]}"
                                update[binding] = field_expr
                                binding_field_map[binding] = field_expr
                                # Auto-declare binding variable with sub-plan output sort
                                if binding not in var_sorts:
                                    sort = out_sorts[i]
                                    sort_name = sort.name() if isinstance(sort, z3.DatatypeSortRef) else str(sort)
                                    plan_def.variables[binding] = sort_name
                                    var_sorts[binding] = sort
                                    vars_by_name[binding] = _Var(binding)
                        for var_name in list(update.keys()):
                            if var_name in binding_field_map:
                                continue  # the binding assignment itself
                            expr_str = update[var_name]
                            for binding, field_expr in binding_field_map.items():
                                expr_str = _re.sub(
                                    r'\b' + _re.escape(binding) + r'\b',
                                    field_expr,
                                    expr_str,
                                )
                            update[var_name] = expr_str
                    guard_str = f"PResult_{pname}.is_accepted({invoke_result_var})"
                elif branch.invoke_outcome == "halted":
                    update = dict(branch.update)
                    guard_str = f"PResult_{pname}.is_halted({invoke_result_var})"
                else:
                    guard_str = None
                    update = dict(branch.update)

                expanded_tdefs.append(TransitionDef(
                    src=intermediate,
                    dst=branch.dst,
                    action="noop",
                    args=[],
                    guard=guard_str,
                    update=update,
                ))

    # ------------------------------------------------------------------
    # 4. Parse transition args: convert [{var: "x"}, {literal: 42}] → (Var, Val, ...)
    # ------------------------------------------------------------------
    transitions: list[Transition] = []
    typing_ctx: dict[str, dict[str, z3.SortRef]] = { s : {} for s in plan_def.states }
    _llm_eval_sort_keys: list[str] = []  # synthetic sorts to remove from custom_sorts after compilation
    for (i, tdef) in enumerate(expanded_tdefs):
        args: list[_Var | Any] = []
        for arg_item in tdef.args:
            if isinstance(arg_item, dict):
                if "var" in arg_item:
                    args.append(vars_by_name.get(arg_item["var"], _Var(arg_item["var"])))
                elif "literal" in arg_item:
                    args.append(arg_item["literal"])
                else:
                    raise ValueError(f"Invalid arg dict (expected 'var' or 'literal'): {arg_item}")
            else:
                args.append(arg_item)

        # --- Handle $llm_eval transitions: create placeholder, defer to iterative phase ---
        llm_eval_spec_compiled = None
        if tdef.action == "$llm_eval" and tdef.llm_eval_def is not None:
            eval_def = tdef.llm_eval_def

            # Resolve output sorts and register output variables eagerly
            # (output types are always known from the declaration).
            out_sorts: list[z3.SortRef] = []
            for odef in eval_def.outputs:
                osort = type_str_to_sort(odef.type, custom_sorts)
                out_sorts.append(osort)
                if odef.name not in var_sorts:
                    var_sorts[odef.name] = osort
                    plan_def.variables[odef.name] = odef.type
                    vars_by_name[odef.name] = _Var(odef.name)

            # Build result sort (needed for placeholder contract).
            if len(eval_def.outputs) == 1:
                result_sort = out_sorts[0]
            else:
                dt_name = f"LLMEval_{tdef.src}_{i}"
                dt = z3.Datatype(dt_name)
                field_list = [(f"_f_{odef.name}", out_sorts[i]) for i, odef in enumerate(eval_def.outputs)]
                dt.declare("mk", *field_list)
                result_sort = dt.create()
                custom_sorts[dt_name] = result_sort
                _llm_eval_sort_keys.append(dt_name)

            result_const = z3.Const("$__result__", result_sort)

            # Placeholder contract — real contract built in iterative phase.
            contract_key = f"$llm_eval_{tdef.src}_{i}"
            contracts[contract_key] = ActionContract(
                params=(),
                result=result_const,
                pre=z3.BoolVal(True),
                post=z3.BoolVal(True),
            )
            tdef_action = contract_key

        # --- Handle $foreach transitions: create placeholder, defer to iterative phase ---
        elif tdef.action == "$foreach" and tdef.foreach_def is not None:
            fdef = tdef.foreach_def
            # Register result variable
            # Result sort will be determined during iterative phase once the
            # tool's return type is known. Use a placeholder for now.
            if fdef.result_var not in var_sorts:
                # We don't know the tool's return type yet; mark for deferred.
                pass
            contract_key = f"$foreach_{tdef.src}_{i}"
            # Placeholder contract — real one built in iterative phase.
            contracts[contract_key] = ActionContract(
                params=(),
                result=z3.Const("$__foreach_results__", z3.IntSort()),  # placeholder sort
                pre=z3.BoolVal(True),
                post=z3.BoolVal(True),
            )
            tdef_action = contract_key
        else:
            tdef_action = tdef.action

        if tdef_action not in contracts:
            from soteria.utils.exceptions import UnrecoverableError
            invoke_hint = ""
            invoke_name = f"__invoke__{tdef_action}"
            if invoke_name in contracts:
                invoke_hint = (
                    f"\n\nIt looks like '{tdef_action}' is a sub-plan, not a tool. "
                    f"Use 'match invoke({tdef_action}, args): case accepted(...): ... case halted(): ...' "
                    f"instead of 'call({tdef_action}, ...)'."
                )
            logger.error(f"Transition {tdef.src} --[{tdef_action}]--> {tdef.dst} has no registered contract; available contracts: {', '.join(contracts.keys())}")
            raise UnrecoverableError(
                f"Transition action {tdef_action!r} has no registered tool contract; cannot compile transition.\n"
                f"Fix: use one of the available tools: {', '.join(contracts.keys())}. Check spelling of the tool name."
                f"{invoke_hint}"
            )

        is_sub_plan = tdef.sub_plan_call is not None
        sub_plan_name = tdef.sub_plan_call.plan_name if tdef.sub_plan_call else None

        # Guard and update start as strings; will be parsed iteratively.
        # For foreach transitions, args are in foreach_spec.args_template, not t.args.
        t_args = () if tdef.foreach_def is not None else tuple(args)
        transitions.append(Transition(
            src=tdef.src,
            dst=tdef.dst,
            action=tdef_action,
            args=t_args,
            return_type=contracts[tdef_action].result.sort(),
            contract=contracts[tdef_action],
            raw_args=t_args,
            is_sub_plan=is_sub_plan,
            sub_plan_name=sub_plan_name,
            invoke_outcome=tdef.invoke_outcome,
            sub_plan_output_bindings=tdef.invoke_output_bindings,
            llm_eval_spec=llm_eval_spec_compiled,
            # Leave guard/update as defaults; parsed below.
        ))
        typing_ctx[tdef.dst] |= {
            transitions[-1].result_var_name(): transitions[-1].return_type
        }

    # Keep the raw DSL strings alongside each transition for deferred parsing.
    raw_guards: list[str | None] = [t.guard for t in expanded_tdefs]
    raw_updates: list[dict[str, str]] = [dict(t.update) for t in expanded_tdefs]
    # Python-source equivalents for error reporting (populated by py_parser).
    raw_guards_py: list[str | None] = [getattr(t, 'guard_py', None) for t in expanded_tdefs]
    raw_updates_py: list[dict[str, str]] = [dict(getattr(t, 'update_py', {})) for t in expanded_tdefs]
    args_processed_transitions = set()

    # ------------------------------------------------------------------
    # 4. Build initial state summary (Var → z3 constant)
    # ------------------------------------------------------------------
    states: dict[str, dict] = {s: {} for s in plan_def.states}
    init_state: dict[str, z3.ExprRef] = {}
    # Create z3 constants for ALL input variables (including those without concrete values).
    for vname in plan_def.input_names:
        if vname not in var_sorts:
            continue
        sort = var_sorts[vname]
        init_state[vname] = z3.Const(vname, sort)
    states[plan_def.initial_state] = init_state

    # ------------------------------------------------------------------
    # 5. Parse inputs and requires (Var → z3 constraints)
    # ------------------------------------------------------------------
    input_constraints: dict[str, z3.BoolRef] = {}
    initial_ctx: dict[str, Val] = {}
    # Concrete initial values (main plan inputs)
    for vname, raw_value in plan_def.initial_ctx.items():
        z3_value = _parse(str(raw_value), {}, custom_sorts)
        py_value = from_z3(z3_value, tool_registry.nominal_pyty_ctx)
        initial_ctx[vname] = py_value
        z3_var = init_state[vname]
        input_constraints[vname] = (z3_var == z3_value)

    # Requires preconditions (sub-plan inputs)
    if plan_def.requires:
        from soteria.verify.language.core import _free_vars
        input_sort_ctx = {vname: var_sorts[vname] for vname in plan_def.input_names if vname in var_sorts}
        for i, req_str in enumerate(plan_def.requires):
            try:
                req_expr = _parse(req_str, input_sort_ctx, custom_sorts)
            except (SyntaxError, z3.Z3Exception) as exc:
                raise SyntaxError(
                    f"Error in plan '{plan_def.name}' requires[{i}] '{req_str}': {exc}"
                ) from exc
            for vname in plan_def.input_names:
                if vname in _free_vars(req_expr):
                    if vname in input_constraints:
                        input_constraints[vname] = z3.And(input_constraints[vname], req_expr)
                    else:
                        input_constraints[vname] = req_expr

    # ------------------------------------------------------------------
    # 6. Assemble the Plan
    # ------------------------------------------------------------------
    # Resolve output_vars sorts
    output_vars_sorts: dict[str, z3.SortRef] = {}
    for oname, otype in plan_def.outputs.items():
        output_vars_sorts[oname] = type_str_to_sort(otype, custom_sorts)

    # Include sub-plan invoke actions and llm_eval actions in the action set
    invoke_actions = {t.action for t in transitions if t.is_sub_plan}
    llm_eval_actions = {t.action for t in transitions if t.llm_eval_spec is not None}

    plan = Plan(
        name=plan_def.name,
        states=states,
        initial_states={plan_def.initial_state},
        actions={tdef.name for tdef in tool_defs} | invoke_actions | llm_eval_actions,
        contracts=contracts,
        transitions=transitions,
        accepting=set(plan_def.accepting),
        halting=set(plan_def.halting),
        input_constraints=input_constraints,
        input_names=plan_def.input_names,
        concrete_initial_ctx=initial_ctx,
        tool_registry=tool_registry,
        sort_ctx=custom_sorts,
        typing_ctx=typing_ctx,  # also populated iteratively below
        output_vars=output_vars_sorts,
        plan_registry=plan_registry,
        source=plan_def.source,
    )

    # ------------------------------------------------------------------
    # 7. Iterative type-context propagation and expression parsing
    # ------------------------------------------------------------------
    # Seed typing context for initial state from all input variables (not just those with values).
    init_type_ctx = {vname: var_sorts[vname] for vname in plan_def.input_names if vname in var_sorts}
    plan.typing_ctx |= {
        plan.initial_label: init_type_ctx if plan.initial_label not in plan.typing_ctx
                        else {**plan.typing_ctx[plan.initial_label], **init_type_ctx}
    }

    def _update_ctx(state_label: str, var_name: str, sort: z3.SortRef) -> bool:
        """Add a sort to the type context; return True if newly added. Raise on conflicts."""
        if state_label not in plan.typing_ctx:
            plan.typing_ctx[state_label] = {}
        if var_name in plan.typing_ctx[state_label]:
            existing = plan.typing_ctx[state_label][var_name]
            if existing == sort:
                return False
            raise TypeError(
                f"Type conflict for variable '{var_name}' at state '{state_label}': "
                f"incoming edges provide conflicting sorts {existing} and {sort}"
            )
        plan.typing_ctx[state_label][var_name] = sort
        return True

    changed = True
    while changed:
        changed = False
        queue = [plan.initial_label]
        visited: set[str] = set()
        while queue:
            s = queue.pop(0)
            if s in visited:
                continue
            visited.add(s)

            # Propagate type context from incoming edges.
            for t in plan.transitions_to(s):
                prev_ctx = plan.typing_ctx.get(t.src, {})
                for v, sort in prev_ctx.items():
                    if _update_ctx(s, v, sort):
                        changed = True
                # Sorts introduced by already-parsed updates.
                for var, upd in t.update.items():
                    if isinstance(upd, z3.ExprRef):
                        if _update_ctx(s, var, upd.sort()):
                            changed = True

            if s not in plan.typing_ctx:
                # Can't parse outgoing exprs yet — no type info.
                continue

            ctx = plan.typing_ctx[s]

            # Parse guards and updates for outgoing transitions.
            for idx, t in enumerate(plan.transitions):
                if t.src != s:
                    continue

                # Guard
                now_parsing = None
                now_parsing_py = None
                try:
                    if raw_guards[idx] is not None and raw_guards[idx] != "otherwise" and isinstance(t.guard, z3.BoolRef) and z3.is_true(t.guard):
                        try:
                            now_parsing = t.guard
                            now_parsing_py = raw_guards_py[idx]
                            t.guard = _parse(str(raw_guards[idx]), ctx, custom_sorts)
                            raw_guards[idx] = None  # mark as parsed
                            changed = True
                        except IncompleteContextError as exc:
                            pass  # retry on next iteration when more context is available

                    # Update and args
                    remaining: dict[str, str] = {}
                    for var_name, expr_str in raw_updates[idx].items():
                        contract = contracts.get(t.action)
                        if expr_str == "$__result__" and contract is not None:
                            t.update[var_name] = contract.result
                            changed = True
                        else:
                            try:
                                now_parsing = str(expr_str)
                                now_parsing_py = raw_updates_py[idx].get(var_name)
                                t.update[var_name] = _parse(str(expr_str), ctx | {'$__result__': contract.result.sort()}, custom_sorts)
                                changed = True
                            except IncompleteContextError as exc:
                                remaining[var_name] = expr_str
                    raw_updates[idx] = remaining

                    if idx not in args_processed_transitions:
                        args_processed = True
                        processed_args = []
                        for arg in t.args:
                            if isinstance(arg, _Var):
                                processed_args.append(arg)
                                continue
                            try:
                                # Try parsing the arg as an expression in the current context.
                                # This allows args to refer to variables in the state or to contract results.
                                now_parsing = str(arg)
                                processed_args.append(_parse(str(arg), ctx, custom_sorts))
                            except IncompleteContextError:
                                args_processed = False
                        if args_processed:
                            plan.transitions[idx].args = tuple(processed_args)
                            args_processed_transitions.add(idx)

                    # Deferred llm_eval compilation: build the real contract
                    # and LLMEvalSpec once the full type context is available.
                    if (t.llm_eval_spec is None
                        and hasattr(expanded_tdefs[idx], 'llm_eval_def')
                        and expanded_tdefs[idx].llm_eval_def is not None):
                        from soteria.plan.transition import LLMEvalSpec as _LLMEvalSpec
                        eval_def = expanded_tdefs[idx].llm_eval_def

                        # Check that all infer args have known sorts now.
                        # infer() args must be variable names (not expressions).
                        all_arg_sorts = {}
                        for aname in eval_def.args:
                            if aname in ctx:
                                all_arg_sorts[aname] = ctx[aname]
                            elif aname in var_sorts:
                                all_arg_sorts[aname] = var_sorts[aname]
                        if len(all_arg_sorts) == len(eval_def.args):
                            now_parsing = eval_def.ensures
                            now_parsing_py = eval_def.ensures_py
                            # Build ensures env from full context + outputs.
                            ensures_env = dict(ctx)
                            ensures_env.update(all_arg_sorts)
                            out_sorts_iter = []
                            out_type_strs_iter = []
                            for odef in eval_def.outputs:
                                osort = type_str_to_sort(odef.type, custom_sorts)
                                out_sorts_iter.append(osort)
                                out_type_strs_iter.append(odef.type)
                                ensures_env[odef.name] = osort

                            result_sort = t.return_type
                            result_const = z3.Const("$__result__", result_sort)
                            if len(eval_def.outputs) == 1:
                                ensures_env["$__result__"] = result_sort

                            ensures_expr = _parse(eval_def.ensures, ensures_env, custom_sorts)

                            # Substitute output var names → $__result__ in postcondition
                            if len(eval_def.outputs) == 1:
                                oname = eval_def.outputs[0].name
                                ensures_post = z3.substitute(
                                    ensures_expr,
                                    (z3.Const(oname, out_sorts_iter[0]), result_const),
                                )
                            else:
                                subs = []
                                for i, odef in enumerate(eval_def.outputs):
                                    accessor = result_sort.accessor(0, i)
                                    subs.append((z3.Const(odef.name, out_sorts_iter[i]), accessor(result_const)))
                                ensures_post = z3.substitute(ensures_expr, *subs)

                            param_consts = [z3.Const(a, all_arg_sorts[a]) for a in eval_def.args]
                            synthetic_contract = ActionContract(
                                params=tuple(param_consts),
                                result=result_const,
                                pre=z3.BoolVal(True),
                                post=ensures_post,
                            )
                            contracts[t.action] = synthetic_contract
                            t.contract = synthetic_contract

                            t.llm_eval_spec = _LLMEvalSpec(
                                output_names=tuple(o.name for o in eval_def.outputs),
                                output_sorts=tuple(out_sorts_iter),
                                output_type_strs=tuple(out_type_strs_iter),
                                arg_names=tuple(eval_def.args),
                                arg_sorts=tuple(all_arg_sorts[a] for a in eval_def.args),
                                ensures=ensures_expr,
                                ensures_str=eval_def.ensures,
                                hint=eval_def.hint,
                                retries=eval_def.retries,
                                model=eval_def.model,
                            )
                            changed = True

                except SyntaxError as exc:
                    display_expr = now_parsing_py or now_parsing
                    raise SyntaxError(
                        f"Expression syntax error: Error in transition {t.src} -> {t.dst} (action={t.action!r}) when parsing {display_expr}: {exc}"
                    ) from exc
                except z3.Z3Exception as exc:
                    display_expr = now_parsing_py or now_parsing
                    raise SyntaxError(
                        f"Type error in transition {t.src} -> {t.dst} (action={t.action!r}) when parsing {display_expr}: {exc}"
                    ) from exc

                # Deferred foreach compilation
                if (t.foreach_spec is None
                    and hasattr(expanded_tdefs[idx], 'foreach_def')
                    and expanded_tdefs[idx].foreach_def is not None):
                    from soteria.plan.transition import ForeachSpec as _ForeachSpec
                    fdef = expanded_tdefs[idx].foreach_def
                    try:
                        list_z3 = _parse(fdef.list_expr, ctx, custom_sorts)
                    except Exception:
                        pass  # Not ready yet
                    else:
                        from soteria.utils.z3_types import is_list_sort, list_elem_sort, list_sort as _list_sort
                        if is_list_sort(list_z3.sort()):
                            elem_sort = list_elem_sort(list_z3.sort())
                            elem_guard_z3 = None
                            if fdef.elem_guard:
                                elem_ctx = dict(ctx)
                                elem_ctx[fdef.elem_var] = elem_sort
                                try:
                                    elem_guard_z3 = _parse(fdef.elem_guard, elem_ctx, custom_sorts)
                                except Exception:
                                    pass
                            tool_contract = contracts.get(fdef.action)
                            if tool_contract is not None:
                                tool_return_sort = tool_contract.result.sort()
                                result_sort = _list_sort(tool_return_sort)
                                if fdef.result_var not in var_sorts:
                                    var_sorts[fdef.result_var] = result_sort
                                    plan_def.variables[fdef.result_var] = str(result_sort)
                                    vars_by_name[fdef.result_var] = _Var(fdef.result_var)
                                result_const = z3.Const("$__foreach_results__", result_sort)
                                # Build universally quantified postcondition:
                                # ForAll(i, 0 <= i < len(result) =>
                                #   Post_tool(result[i], args[elem := list[i]]))
                                from soteria.utils.z3_types import list_get, list_len, list_elems
                                tool_post = tool_contract.post
                                if z3.is_true(tool_post):
                                    foreach_post = z3.BoolVal(True)
                                else:
                                    fi = z3.FreshInt("fi")
                                    elem_const = z3.Const(fdef.elem_var, elem_sort)
                                    # Substitute tool result with result_list[i]
                                    post_at_i = z3.substitute(
                                        tool_post,
                                        (tool_contract.result, list_get(result_const, fi)),
                                    )
                                    # Substitute elem_var with list_expr[i] in params
                                    for j, arg_dict in enumerate(fdef.args):
                                        if j < len(tool_contract.params):
                                            if isinstance(arg_dict, dict) and "var" in arg_dict and arg_dict["var"] == fdef.elem_var:
                                                post_at_i = z3.substitute(
                                                    post_at_i,
                                                    (tool_contract.params[j], list_get(list_z3, fi)),
                                                )
                                    # Apply elem guard if present
                                    guard_at_i = z3.BoolVal(True)
                                    if elem_guard_z3 is not None:
                                        guard_at_i = z3.substitute(
                                            elem_guard_z3,
                                            (elem_const, list_get(list_z3, fi)),
                                        )
                                    foreach_post = z3.ForAll(
                                        [fi],
                                        z3.Implies(
                                            z3.And(fi >= 0, fi < list_len(result_const), guard_at_i),
                                            post_at_i,
                                        ),
                                    )
                                foreach_contract = ActionContract(
                                    params=tool_contract.params,
                                    result=result_const,
                                    pre=tool_contract.pre,
                                    post=foreach_post,
                                )
                                contracts[t.action] = foreach_contract
                                t.contract = foreach_contract
                                t.return_type = result_sort
                                # Update typing_ctx: replace the placeholder
                                # Int sort with the actual ListArr sort.
                                plan.typing_ctx[t.dst][t.result_var_name()] = result_sort
                                # Parse args with elem in scope
                                elem_ctx = dict(ctx)
                                elem_ctx[fdef.elem_var] = elem_sort
                                args_template = []
                                for arg_dict in fdef.args:
                                    if isinstance(arg_dict, dict):
                                        if "var" in arg_dict:
                                            args_template.append(Var(arg_dict["var"]))
                                        elif "literal" in arg_dict:
                                            try:
                                                args_template.append(_parse(str(arg_dict["literal"]), elem_ctx, custom_sorts))
                                            except Exception as exc:
                                                raise ValueError(
                                                    f"Error compiling plan '{plan_def.name}': "
                                                    f"foreach at {t.src}->{t.dst}: "
                                                    f"cannot parse arg '{arg_dict['literal']}' "
                                                    f"with element type {elem_sort}: {exc}"
                                                ) from exc
                                    else:
                                        args_template.append(arg_dict)
                                t.foreach_spec = _ForeachSpec(
                                    elem_var=fdef.elem_var,
                                    list_expr=list_z3,
                                    elem_guard=elem_guard_z3,
                                    action=fdef.action,
                                    tool_contract=tool_contract,
                                    args_template=tuple(args_template),
                                    result_sort=result_sort,
                                    result_var=fdef.result_var,
                                )
                                t.update[fdef.result_var] = result_const
                                args_processed_transitions.add(idx)

                queue.append(t.dst)

    # ------------------------------------------------------------------
    # 7b. Resolve ``otherwise`` guards
    # ------------------------------------------------------------------
    # ``otherwise`` is syntactic sugar for NOT(g1 OR g2 OR ...) where
    # g1..gN are the other guards leaving the same source state.
    for idx, t in enumerate(plan.transitions):
        if raw_guards[idx] == "otherwise":
            # Detect siblings whose guard failed to parse (raw_guards[jdx] is still
            # a non-None string) — their guard is still the BoolVal(True) sentinel,
            # so including them would produce NOT(True) = False (unreachable) or
            # silently exclude them (wrong coverage).  Raise an error instead.
            unparsed_siblings = [
                (jdx, other, raw_guards[jdx])
                for jdx, other in enumerate(plan.transitions)
                if other.src == t.src and jdx != idx
                and raw_guards[jdx] is not None
                and raw_guards[jdx] != "otherwise"
            ]
            if unparsed_siblings:
                details = "; ".join(
                    f"{other.src}->{other.dst}: {raw_guards_py[jdx] or rg!r}"
                    for jdx, other, rg in unparsed_siblings
                )
                raise ValueError(
                    f"Cannot resolve 'otherwise' guard on {t.src}->{t.dst}: "
                    f"sibling guard(s) failed to parse: {details}. "
                    f"Fix the sibling guard expression(s) first."
                )
            sibling_guards = [
                other.guard
                for jdx, other in enumerate(plan.transitions)
                if other.src == t.src and jdx != idx
                and isinstance(other.guard, z3.BoolRef)
                and not z3.is_true(other.guard)
            ]
            if not sibling_guards:
                # No siblings with explicit guards — otherwise is unconditional
                t.guard = z3.BoolVal(True)
            else:
                t.guard = z3.simplify(z3.Not(z3.Or(*sibling_guards)))
            raw_guards[idx] = None

    # ------------------------------------------------------------------
    # 8. Sanity check: no DSL strings remain unparsed; type compatible
    # ------------------------------------------------------------------
    for idx, t in enumerate(plan.transitions):
        avail_at_src = [k for k in plan.typing_ctx.get(t.src, {}) if k == "$__result__" or not k.startswith("$")]
        if raw_guards[idx] is not None:
            display_guard = raw_guards_py[idx] or raw_guards[idx]
            raise ValueError(
                f"Unparsed guard on {t.src}->{t.dst}: {display_guard!r}.\n"
                f"Variables available at state '{t.src}': {avail_at_src}\n"
                f"Fix: the guard references a variable that is not available at state '{t.src}'. "
                f"Declare it in the inputs block or assign it via an update expression in a state "
                f"that precedes '{t.src}'."
            )
        if raw_updates[idx]:
            display_updates = {
                k: raw_updates_py[idx].get(k, v)
                for k, v in raw_updates[idx].items()
            }
            # Determine which failing variables are assigned in the SAME transition
            # (parallel-update confusion) vs. simply missing.
            assigned_in_same_transition = set(t.update.keys()) | set(display_updates.keys())
            parallel_culprits = []
            for upd_var, upd_expr in display_updates.items():
                for other_var in assigned_in_same_transition:
                    if other_var != upd_var and other_var in str(upd_expr):
                        parallel_culprits.append((upd_var, other_var))
            if parallel_culprits:
                culprit_hints = "; ".join(
                    f"'{dst}' reads '{src}' which is assigned in the same block"
                    for dst, src in parallel_culprits
                )
                raise ValueError(
                    f"Unparsed updates on {t.src}->{t.dst}: {display_updates}.\n"
                    f"Variables available at state '{t.src}': {avail_at_src}\n"
                    f"Fix: PARALLEL UPDATE CONFLICT — {culprit_hints}. "
                    f"Updates in the same state are evaluated in parallel: every RHS sees the "
                    f"*pre-update* values, so one update cannot read a variable that another update "
                    f"in the same state is writing. "
                    f"Solution: move the dependent assignment to a new intermediate state that "
                    f"goto()s into {t.dst}, so it runs *after* {t.src} has committed its updates. "
                    f"Alternatively, inline the sub-expression directly (e.g. replace '{parallel_culprits[0][0]}' "
                    f"with its full RHS inline in the expression that needs it)."
                )
            raise ValueError(
                f"Unparsed updates on {t.src}->{t.dst}: {display_updates}.\n"
                f"Variables available at state '{t.src}': {avail_at_src}\n"
                f"Fix: the update expression references a variable that is not available at state '{t.src}'. "
                f"Ensure all variables used in the RHS are declared in inputs or assigned in a state "
                f"that precedes '{t.src}'."
            )
        if idx not in args_processed_transitions and t.llm_eval_spec is None and t.foreach_spec is None:
            raise ValueError(
                f"Unprocessed args on {t.src}->{t.dst}: {t.args}.\n"
                f"Variables available at state '{t.src}': {avail_at_src}\n"
                f"Fix: a call argument references a variable not available at state '{t.src}'. "
                f"Declare it in inputs or assign it in a state that precedes '{t.src}'."
            )
        # Check that deferred llm_eval was compiled.
        if (t.llm_eval_spec is None
            and idx < len(expanded_tdefs)
            and hasattr(expanded_tdefs[idx], 'llm_eval_def')
            and expanded_tdefs[idx].llm_eval_def is not None):
            raise ValueError(
                f"llm_eval on {t.src}->{t.dst} could not be compiled: "
                f"not all infer arguments have known types at state '{t.src}'.\n"
                f"Variables available at state '{t.src}': {avail_at_src}\n"
                f"Fix: ensure all infer(...) arguments are declared or assigned before state '{t.src}'. Moreover, infer(...) only takes variables, not expressions."
            )

        # then, check whether args match the sorts of parameters taken by the action
        # (skip for foreach — args are templates with elem_var, not resolved)
        contract = contracts.get(t.action)
        if contract is not None and t.foreach_spec is None:
            for arg, param in zip(t.args, contract.params):
                if isinstance(arg, _Var):
                    if arg.name not in plan.typing_ctx[t.src]:
                        raise TypeError(
                            f"Variable argument {arg} in transition {t.src}->{t.dst} is not defined in source state {t.src}.\n"
                            f"Fix: assign '{arg.name}' a value before state '{t.src}', or declare it in inputs."
                        )
                    arg_sort = plan.typing_ctx[t.src][arg.name]
                else:
                    arg_sort = arg.sort()
                if arg_sort != param.sort():
                    raise TypeError(
                        f"Type mismatch for argument {arg} of action {t.action} on transition {t.src}->{t.dst}: "
                        f"expected {param.sort()}, got {arg_sort}.\n"
                        f"Fix: ensure the argument has the correct type. "
                        f"Use .field to extract a typed field from a datatype, or convert the value."
                    )

    # ------------------------------------------------------------------
    # 8. Parse ensures postconditions (over input + output variables)
    # ------------------------------------------------------------------
    if plan_def.ensures:
        ensures_sort_ctx: dict[str, z3.SortRef] = {}
        for vname in plan_def.input_names:
            if vname in var_sorts:
                ensures_sort_ctx[vname] = var_sorts[vname]
        for oname, osort in output_vars_sorts.items():
            ensures_sort_ctx[oname] = osort
        for i, ens_str in enumerate(plan_def.ensures):
            try:
                ens_expr = _parse(ens_str, ensures_sort_ctx, custom_sorts)
            except (SyntaxError, z3.Z3Exception) as exc:
                raise SyntaxError(
                    f"Error in plan '{plan_def.name}' ensures[{i}] '{ens_str}': {exc}"
                ) from exc
            plan.ensures.append(ens_expr)

    plan.axioms = _plan_axioms
    plan.analyze()
    logger.info("Compilation succeeded...")

    return plan


