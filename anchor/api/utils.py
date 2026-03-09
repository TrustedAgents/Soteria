"""Utility helpers for constructing Anchor API objects from Python callables."""

from __future__ import annotations

import inspect
from typing import Any, Callable, List, Dict, Literal, Optional, Union, get_args, get_origin, get_type_hints
from types import UnionType

import z3
import traceback

from anchor.api.data_model_transformer import _type_to_sort, to_z3_datatype, _is_data_model
from anchor.mcp.schemas import ContractDef, ParamDef, PlanDef, ToolDef
from anchor.verify.expr_parser import parse_expr, type_str_to_sort
from anchor.plan.transition import ActionContract, Transition, Val
from anchor.plan import Plan


def type_to_str(ty: type) -> str:
    """Convert a Python type to an Anchor DSL type string.

    Handles built-in types, common generics (List, Dict), and data-model types
    (Pydantic BaseModel, dataclass) by converting them to Z3 datatypes and using
    the datatype name as the type string.  For unsupported types, returns "unknown".
    """
    origin = get_origin(ty)
    args = get_args(ty)
    if ty is str:
        return "str"
    elif ty is int:
        return "int"
    elif ty is float:
        return "real"
    elif ty is bool:
        return "bool"
    elif origin is list or origin is List:
        elem_type = args[0] if args else Any
        return f"list[{type_to_str(elem_type)}]"
    elif origin is dict or origin is Dict:
        key_type, val_type = args if args else (Any, Any)
        return f"dict[{type_to_str(key_type)}, {type_to_str(val_type)}]"
    elif origin is Union or origin is UnionType:
        # Handle Union types (e.g., "int | str")
        type_strs = [type_to_str(arg) for arg in args]
        return " | ".join(type_strs)
    elif origin is Optional:
        return f'Optional[{type_to_str(args[0])}]'
    elif _is_data_model(ty):
        # Convert data-model type to Z3 datatype and use the datatype name as the type string.
        return ty.__name__
    else:
        return "unknown"


# ---------------------------------------------------------------------------
# Tool registry  (eval_action)
# ---------------------------------------------------------------------------

class ToolRegistry:
    """
    Maps action names to Python callables and provides eval_action.

      eval_action(f, args) → (result, None)      on success
                           → (None, error_str)   on failure
    """

    def __init__(self, tools: dict[str, Callable[..., Val]] | None = None, typing_ctx: dict[type, z3.SortRef] | None = None) -> None:
        self.tools: dict[str, Callable[..., Val]] = tools or {}
        self.typing_ctx: dict[type, z3.SortRef] = typing_ctx or {}
        self.defs: dict[str, ToolDef] = {}

    def register(self, tool_def: ToolDef) -> None:
        self.tools[tool_def.name] = tool_def.callable
        self.defs[tool_def.name] = tool_def

    def update_typing_ctx(self, new_ctx: dict[type, z3.SortRef]) -> None:
        self.typing_ctx.update(new_ctx)

    @property
    def tool_defs(self) -> List[ToolDef]:
        return list(self.defs.values())

    def eval_action(
        self,
        action: str,
        args: tuple[Val, ...],
    ) -> tuple[Val, None] | tuple[None, str]:
        fn = self.tools.get(action)
        if fn is None:
            return None, f"Unknown action: {action!r}"
        try:
            result = fn(*args)
            return result, None
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)

# ---------------------------------------------------------------------------
# tool_def_from_callable
# ---------------------------------------------------------------------------

def tool_def_from_callable(
    fn: Callable[..., Val],
    tool_registry: ToolRegistry,
    *,
    name: str | None = None,
    description: str | None = None,
    param_types: dict[str, str] | None = None,
    result_type: str | None = None,
    pre: str | None = None,
    post: str | None = None,
    intervention: str = "auto",
) -> ToolDef:
    """Build a :class:`ToolDef` from a Python callable.

    Type information is inferred from the callable's signature and type
    annotations.  Explicit overrides (via *param_types*, *result_type*)
    take precedence.  Data-model types (Pydantic ``BaseModel``,
    ``dataclass``) are automatically converted to Z3 datatypes via
    :func:`~anchor.api.data_model_transformer.to_z3_datatype`; nested
    data models are handled recursively.

    Parameters
    ----------
    fn : callable
        The tool implementation.
    name : str | None
        Tool name.  Defaults to ``fn.__name__``.
    description : str | None
        Tool description.  Defaults to the first line of the docstring,
        or the tool name if no docstring is available.
    param_types : dict[str, str] | None
        Explicit Anchor type strings keyed by parameter name, overriding
        annotation-based inference (e.g. ``{"amount": "real"}``).
    result_type : str | None
        Anchor type string for the return value.  Inferred from the
        return annotation when not provided; defaults to ``"int"``.
    pre : str | None
        Precondition DSL expression string (e.g. ``"amount > 0"``).
    post : str | None
        Postcondition DSL expression string
        (e.g. ``"$__result__ >= 0"``).
    intervention : str
        Intervention policy: ``"auto"``, ``"human"``, or ``"judge"``.

    Returns
    -------
    tuple[ToolDef, dict[str, z3.SortRef], dict[type, z3.SortRef]]
        The constructed tool definition and mappings of discovered custom
        datatype names and types to their Z3 sorts (empty when no data-model types
        are found in the signature).

    Examples
    --------
    >>> def withdraw(account: str, amount: int) -> int: ...
    >>> td, sorts = tool_def_from_callable(withdraw, pre="amount > 0",
    ...                                   post="$__result__ >= 0")

    >>> from dataclasses import dataclass
    >>> @dataclass
    ... class GiftCard:
    ...     source: str
    ...     amount: float
    >>> def redeem(card: GiftCard) -> float: ...
    >>> td, sorts = tool_def_from_callable(redeem)
    >>> assert "GiftCard" in sorts
    """
    tool_name = name or fn.__name__

    # Description: first line of docstring, or fall back to tool name.
    if description is None:
        doc = inspect.getdoc(fn)
        description = doc.split("\n", 1)[0].strip() if doc else tool_name

    # Resolve type hints (handles forward references).
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    sig = inspect.signature(fn)
    overrides = param_types or {}
    type_map: dict[type, z3.SortRef] = {}

    # Build parameter definitions.
    param_defs: list[ParamDef] = []
    for pname, _param in sig.parameters.items():
        if pname in ("self", "cls"):
            continue
        if pname in overrides:
            ptype = overrides[pname]
        elif pname in hints:
            type_map[hints[pname]] = _type_to_sort(hints[pname], type_map) if pname in hints else None
            ptype = hints[pname]
        else:
            ptype = Any
        param_defs.append(ParamDef(name=pname, type=ptype))

    # Determine return type.
    if result_type is not None:
        ret_type = result_type
    elif "return" in hints:
        type_map[hints["return"]] = _type_to_sort(hints["return"], type_map) if "return" in hints else None
        ret_type = hints["return"]
    else:
        ret_type = Any

    # Build contract if pre or post is provided.
    contract_def: ContractDef | None = None
    contract_source: str = "placeholder" if not (pre or post) else "explicit"
    contract_params = [ParamDef(name=p.name, type=p.type) for p in param_defs]
    contract_def = ContractDef(
        params=contract_params,
        result_type=ret_type,
        pre=pre if pre is not None else "true",
        post=post if post is not None else "true",
    )

    # Derive custom_sorts: type-name string → Z3 sort.
    custom_sorts: dict[type, z3.SortRef] = {
        cls: sort
        for cls, sort in type_map.items()
        if isinstance(sort, z3.SortRef)
    }

    tool_def = ToolDef(
        name=tool_name,
        description=description,
        parameters=param_defs,
        callable=fn,
        contract_def=contract_def,
        intervention=intervention,
        contract_source=contract_source,
    )

    tool_registry.register(tool_def)
    tool_registry.update_typing_ctx(custom_sorts)

    return tool_def

def compile_plan(
    plan_def: PlanDef,
    tool_defs: List[ToolDef],
    custom_sorts: dict[str, z3.SortRef] | None = None,
) -> Plan:
    """Build a Plan from a PlanDef with iterative type-context propagation.

    Unlike :func:`~anchor.mcp.plan_builder.build_plan` which requires the
    full type environment upfront, this function starts with the initial
    state's declared variable types and iteratively propagates sort
    information along transitions, parsing DSL string expressions as each
    state's type context becomes available.  This handles plans where
    variables are introduced by updates along edges that may not be
    reachable in a single forward pass.

    Parameters
    ----------
    plan_def : PlanDef
        The plan definition (states, transitions with DSL strings, etc.).
    tool_defs : dict[str, ToolDef]
        Registered tools with contract definitions.
    custom_sorts : dict[str, z3.SortRef] | None
        Custom datatype sorts for resolving non-primitive type strings.
    """
    from anchor.plan.transition import Var as _Var
    from anchor.mcp.plan_builder import compile_contract

    if custom_sorts is None:
        custom_sorts = {}

    # ------------------------------------------------------------------
    # 1. Resolve variable sorts from plan_def.variables
    # ------------------------------------------------------------------
    var_sorts: dict[str, z3.SortRef] = {}
    vars_by_name: dict[str, _Var] = {}
    for vname, vtype in plan_def.variables.items():
        if isinstance(vtype, str):
            var_sorts[vname] = type_str_to_sort(vtype, custom_sorts)
        elif vtype in custom_sorts:
            var_sorts[vname] = custom_sorts[vtype]
        else:
            var_sorts[vname] = _type_to_sort(vtype, custom_sorts)
        vars_by_name[vname] = _Var(vname)

    # ------------------------------------------------------------------
    # 2. Compile contracts (ActionContract is frozen — do this once)
    # ------------------------------------------------------------------
    contracts: dict[str, ActionContract] = {}
    for tdef in tool_defs:
        if tdef.contract_def is not None:
            contracts[tdef.name] = compile_contract(tdef.name, tdef.contract_def, custom_sorts)

    # ------------------------------------------------------------------
    # 3. Parse transition args: convert [{var: "x"}, {literal: 42}] → (Var, Val, ...)
    # ------------------------------------------------------------------
    transitions: list[Transition] = []
    for tdef in plan_def.transitions:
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

        # Guard and update start as strings; will be parsed iteratively.
        transitions.append(Transition(
            src=tdef.src,
            dst=tdef.dst,
            action=tdef.action,
            args=tuple(args),
            # Leave guard/update as defaults; parsed below.
        ))

    # Keep the raw DSL strings alongside each transition for deferred parsing.
    raw_guards: list[str | None] = [t.guard for t in plan_def.transitions]
    raw_updates: list[dict[str, str]] = [dict(t.update) for t in plan_def.transitions]

    # ------------------------------------------------------------------
    # 4. Build initial state summary (Var → z3 constant)
    # ------------------------------------------------------------------
    states: dict[str, dict] = {s: {} for s in plan_def.states}
    init_state: dict[_Var, z3.ExprRef] = {}
    for vname, var in vars_by_name.items():
        sort = var_sorts[vname]
        if sort.kind() == z3.Z3_ARRAY_SORT:
            init_state[var] = z3.Array(vname, sort.domain(), sort.range())
        else:
            init_state[var] = z3.Const(vname, sort)
    states[plan_def.initial_state] = init_state

    # ------------------------------------------------------------------
    # 5. Parse input_constraints
    # ------------------------------------------------------------------
    input_constraints: dict[_Var, z3.BoolRef] = {}
    for vname, expr_str in plan_def.input_constraints.items():
        var = vars_by_name.get(vname, _Var(vname))
        input_constraints[var] = parse_expr(expr_str, var_sorts)

    # ------------------------------------------------------------------
    # 6. Assemble the Plan
    # ------------------------------------------------------------------
    plan = Plan(
        states=states,
        initial_states={plan_def.initial_state},
        actions={tdef.name for tdef in tool_defs},
        contracts=contracts,
        transitions=transitions,
        accepting=set(plan_def.accepting),
        input_constraints=input_constraints,
        typing_ctx={},  # populated iteratively below
    )

    # ------------------------------------------------------------------
    # 7. Iterative type-context propagation and expression parsing
    # ------------------------------------------------------------------
    plan.typing_ctx: dict[str, dict[str, z3.SortRef]] = {
        plan.initial_label: dict(var_sorts),
    }

    def _update_ctx(state_label: str, var_name: str, sort: z3.SortRef) -> bool:
        """Add or update a sort in the type context; return True if changed."""
        if state_label not in plan.typing_ctx:
            plan.typing_ctx[state_label] = {}
        if var_name in plan.typing_ctx[state_label] and plan.typing_ctx[state_label][var_name] == sort:
            return False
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
                    if isinstance(var, _Var) and isinstance(upd, z3.ExprRef):
                        if _update_ctx(s, var.name, upd.sort()):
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
                if raw_guards[idx] is not None and isinstance(t.guard, z3.BoolRef) and z3.is_true(t.guard):
                    try:
                        t.guard = parse_expr(raw_guards[idx], ctx)
                        raw_guards[idx] = None  # mark as parsed
                        changed = True
                    except Exception:
                        traceback.print_exc()
                        pass  # retry on next iteration when more context is available

                # Update
                remaining: dict[str, str] = {}
                for var_name, expr_str in raw_updates[idx].items():
                    var = vars_by_name.get(var_name, _Var(var_name))
                    contract = contracts.get(t.action)
                    if expr_str == "$__result__" and contract is not None:
                        t.update[var] = contract.result
                        changed = True
                    else:
                        try:
                            t.update[var] = parse_expr(expr_str, ctx | {'$__result__': contract.result.sort()})
                            changed = True
                        except Exception:
                            traceback.print_exc()
                            remaining[var_name] = expr_str
                raw_updates[idx] = remaining

                queue.append(t.dst)

    # ------------------------------------------------------------------
    # 8. Sanity check: no DSL strings remain unparsed
    # ------------------------------------------------------------------
    for idx, t in enumerate(plan.transitions):
        if raw_guards[idx] is not None:
            raise ValueError(f"Unparsed guard on {t.src}->{t.dst}: {raw_guards[idx]} due to use of undefined variables or sorts!")
        if raw_updates[idx]:
            raise ValueError(
                f"Unparsed updates on {t.src}->{t.dst}: {raw_updates[idx]} due to use of undefined variables or sorts!"
            )

    return plan
