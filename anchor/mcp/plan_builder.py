"""
Translate a PlanDef (JSON-derived) into an Anchor Plan object.

Handles:
- Variable type mapping to z3 sorts
- Transition argument resolution (Var vs literal)
- Guard / update / input_constraint parsing via expr_parser
- Contract compilation from ContractDef DSL strings
"""

from __future__ import annotations

from typing import Any

import z3

from anchor.plan.plan import Plan
from anchor.plan.transition import AbsState, ActionContract, Transition, Var

from anchor.utils.expr_parser import TypeEnv, parse_expr
from .schemas import ContractDef, PlanDef, ToolDef
from anchor.utils.data_model_transformer import _type_to_sort
from anchor.utils.compile import type_str_to_sort


# ---------------------------------------------------------------------------
# Sort mapping
# ---------------------------------------------------------------------------

def _sort_for_type(
    type_str: str | type,
    custom_sorts: dict[str | type, z3.SortRef] | None = None,
) -> z3.SortRef:
    """Convert a type string to a z3 SortRef, consulting *custom_sorts* first."""
    return type_str_to_sort(type_str, custom_sorts=custom_sorts)


# ---------------------------------------------------------------------------
# Datatype construction
# ---------------------------------------------------------------------------

def build_datatype(
    name: str,
    fields: list[tuple[str, str]],
    custom_sorts: dict[str | type, z3.SortRef] | None = None,
) -> z3.DatatypeSortRef:
    """Build a Z3 DatatypeSortRef from a list of (field_name, type_str) pairs.

    Parameters
    ----------
    name : str
        The name for the Z3 datatype (used as the sort name and in the
        constructor ``mk_<name>``).
    fields : list[tuple[str, str]]
        Ordered ``(field_name, type_str)`` pairs describing the fields.
        ``type_str`` may reference any built-in type or a name already present
        in *custom_sorts*.
    custom_sorts : dict[str | type, z3.SortRef] | None
        Previously registered custom sorts for resolving nested datatype
        field types.

    Returns
    -------
    z3.DatatypeSortRef
    """
    dt = z3.Datatype(name)
    accessors = [
        (fname, _sort_for_type(ftype, custom_sorts))
        for fname, ftype in fields
    ]
    dt.declare(f"mk_{name}", *accessors)
    return dt.create()


# ---------------------------------------------------------------------------
# Contract compilation
# ---------------------------------------------------------------------------

def _resolve_type(t: str | type, custom_sorts: dict[str | type, z3.SortRef]):
    if isinstance(t, str):
        return _sort_for_type(t, custom_sorts)
    elif t in custom_sorts:
        return custom_sorts[t]
    else:
        return _type_to_sort(t, custom_sorts)

def compile_contract(
    action: str,
    contract_def: ContractDef,
    custom_sorts: dict[str | type, z3.SortRef] | None = None,
) -> ActionContract:
    """Compile a ContractDef (DSL strings) into an ActionContract (z3 expressions).

    Parameters
    ----------
    action : str
        The action name (used for naming z3 constants).
    contract_def : ContractDef
        The contract definition with DSL expression strings.
    custom_sorts : dict[str | type, z3.SortRef] | None
        Custom datatype sorts for resolving non-primitive type strings in
        parameter and result type annotations, and for dot-access in DSL
        expressions.

    Returns
    -------
    ActionContract
        Compiled z3 contract.
    """
    if custom_sorts is None:
        custom_sorts = {}
    # Build z3 parameter constants
    params: list[z3.ExprRef] = []
    param_env: TypeEnv = {}
    for i, p in enumerate(contract_def.params):
        sort = _resolve_type(p.type, custom_sorts)
        name = p.name
        if sort.kind() == z3.Z3_ARRAY_SORT:
            const = z3.Array(name, sort.domain(), sort.range())
        else:
            const = z3.Const(name, sort)
        params.append(const)
        param_env[name] = sort

    # Build z3 result constant
    result_sort = _resolve_type(contract_def.result_type, custom_sorts)
    if result_sort.kind() == z3.Z3_ARRAY_SORT:
        result = z3.Array("$__result__", result_sort.domain(), result_sort.range())
    else:
        result = z3.Const("$__result__", result_sort)
    param_env["$__result__"] = result_sort

    # Parse pre/post conditions
    pre: z3.BoolRef = z3.BoolVal(True)
    if contract_def.pre:
        pre = parse_expr(contract_def.pre, param_env, custom_sorts)

    post: z3.BoolRef = z3.BoolVal(True)
    if contract_def.post:
        post = parse_expr(contract_def.post, param_env, custom_sorts)

    return ActionContract(
        params=tuple(params),
        result=result,
        pre=pre,
        post=post,
    )


# ---------------------------------------------------------------------------
# Plan building
# ---------------------------------------------------------------------------

def build_plan(
    plan_def: PlanDef,
    tool_defs: dict[str, ToolDef],
    compiled_contracts: dict[str, ActionContract] | None = None,
    custom_sorts: dict[str, z3.SortRef] | None = None,
) -> Plan:
    """Build an Anchor Plan from a PlanDef and tool definitions.

    Parameters
    ----------
    plan_def : PlanDef
        The plan definition from the client LLM.
    tool_defs : dict[str, ToolDef]
        Registered tools with optional contract definitions.
    compiled_contracts : dict[str, ActionContract] | None
        Pre-compiled contracts. If None, contracts are compiled from tool_defs.
    custom_sorts : dict[str, z3.SortRef] | None
        Custom datatype sorts for resolving non-primitive type strings in
        variable declarations, contract params, and DSL expressions (guards,
        updates, input constraints, and dot-access expressions).

    Returns
    -------
    Plan
        The Anchor Plan object, ready for verification.
    """
    # 1. Build variable Vars and z3 sorts
    var_sorts: dict[str, z3.SortRef] = {}
    vars_by_name: dict[str, Var] = {}
    for vname, vtype in plan_def.variables.items():
        var_sorts[vname] = _sort_for_type(vtype, custom_sorts)
        vars_by_name[vname] = Var(vname)

    # 2. Build type environment for expression parsing
    type_env: TypeEnv = dict(var_sorts)

    # 3. Compile contracts from tool_defs if not pre-compiled
    contracts: dict[str, ActionContract] = {}
    if compiled_contracts:
        contracts = dict(compiled_contracts)
    else:
        for tname, tdef in tool_defs.items():
            if tdef.contract_def is not None:
                contracts[tname] = compile_contract(tname, tdef.contract_def, custom_sorts)

    # Add contract param/result sorts to type_env for expression parsing
    for cname, contract in contracts.items():
        for p in contract.params:
            if str(p) not in type_env:
                type_env[str(p)] = p.sort()

    # 4. Build states
    states: dict[str, AbsState] = {}
    for label in plan_def.states:
        if label == plan_def.initial_state:
            # Initial state: str → z3 constant for each variable
            state: AbsState = {}
            for vname, var in vars_by_name.items():
                sort = var_sorts[vname]
                if sort.kind() == z3.Z3_ARRAY_SORT:
                    state[vname] = z3.Array(vname, sort.domain(), sort.range())
                else:
                    state[vname] = z3.Const(vname, sort)
            states[label] = state
        else:
            states[label] = {}

    # 5. Build transitions
    actions: set[str] = set()
    transitions: list[Transition] = []

    for tdef in plan_def.transitions:
        actions.add(tdef.action)

        # Parse args
        args: list[Var | Any] = []
        for arg_dict in tdef.args:
            if isinstance(arg_dict, dict):
                if "var" in arg_dict:
                    args.append(vars_by_name.get(arg_dict["var"], Var(arg_dict["var"])))
                elif "literal" in arg_dict:
                    args.append(arg_dict["literal"])
                else:
                    raise ValueError(f"Invalid arg: {arg_dict}")
            else:
                args.append(arg_dict)

        # Parse guard
        guard: z3.BoolRef = z3.BoolVal(True)
        if tdef.guard:
            guard = parse_expr(tdef.guard, type_env, custom_sorts)

        # Parse update
        update: dict[str, z3.ExprRef] = {}
        contract = contracts.get(tdef.action)
        for var_name, expr_str in tdef.update.items():
            if expr_str == "$__result__" and contract is not None:
                update[var_name] = contract.result
            else:
                update[var_name] = parse_expr(expr_str, type_env, custom_sorts)

        transitions.append(Transition(
            src=tdef.src,
            dst=tdef.dst,
            action=tdef.action,
            args=tuple(args),
            return_type=contract.result.sort(),
            contract=contract,
            guard=guard,
            update=update,
        ))

    # 6. Parse input_constraints
    input_constraints: dict[Var, z3.BoolRef] = {}
    for vname, expr_str in plan_def.input_constraints.items():
        var = vars_by_name.get(vname, Var(vname))
        input_constraints[var] = parse_expr(expr_str, type_env, custom_sorts)

    # 7. Assemble Plan
    return Plan(
        states=states,
        initial_states={plan_def.initial_state},
        actions=actions,
        contracts=contracts,
        transitions=transitions,
        accepting=set(plan_def.accepting),
        input_constraints=input_constraints,
    )
