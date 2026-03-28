"""Utility helpers for constructing Anchor API objects from Python callables."""

from __future__ import annotations

from ast import expr
import inspect
from typing import Any, Callable, List, Dict, Literal, Optional, Tuple, Union, get_args, get_origin, get_type_hints
from types import UnionType

from loguru import logger
import z3
import traceback

from anchor.utils.data_model_transformer import _type_to_sort, to_z3_datatype, _extract_fields, _is_data_model
from anchor.mcp.schemas import ContractDef, ParamDef, PlanDef, ToolDef, ContractDef, TransitionDef
from anchor.utils.expr_parser import parse_expr
from anchor.utils.exceptions import IncompleteContextError
from anchor.plan.transition import AbsState, ActionContract, Transition, Val, Var
from anchor.plan import Plan

_solver = z3.Solver()
_solver.set("timeout", 5000)

class SolverWrapper:
    def __enter__(self):
        _solver.push()
        return _solver
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        _solver.pop()
        if exc_type is not None:
            return False
        return True

def get_solver():
    return SolverWrapper()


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
    elif origin is tuple or origin is Tuple:
        elem_types = args if args else (Any,)
        elem_strs = ", ".join(type_to_str(et) for et in elem_types)
        return f"tuple[{elem_strs}]"
    elif origin is Literal:
        literal_values = args if args else ()
        literal_strs = ", ".join(repr(lv) for lv in literal_values)
        return f"Literal[{literal_strs}]"
    elif ty is dict:
        return "dict"
    elif ty is list:
        return "list"
    elif ty is type(None):
        return "None"
    elif _is_data_model(ty):
        # Convert data-model type to Z3 datatype and use the datatype name as the type string.
        return ty.__name__
    else:
        raise ValueError(f"Unsupported type for conversion to Anchor DSL: {ty!r}")


# ---------------------------------------------------------------------------
# Array / dictionary sort factories and operations
# ---------------------------------------------------------------------------

def array_sort(elem: z3.SortRef = None) -> z3.SortRef:
    """z3 SeqSort for Int-indexed arrays with given element sort."""
    if elem is None:
        elem = z3.IntSort()
    return z3.SeqSort(elem)


def dict_sort(val: z3.SortRef = None) -> z3.SortRef:
    """z3 ArraySort for String-keyed dicts with given value sort."""
    if val is None:
        val = z3.IntSort()
    return z3.ArraySort(z3.StringSort(), val)


def select(arr: z3.ArrayRef, idx) -> z3.ExprRef:
    """Shorthand for z3.Select — read arr[idx]."""
    return z3.Select(arr, idx)


def store(arr: z3.ArrayRef, idx, val) -> z3.ArrayRef:
    """Shorthand for z3.Store — return new array with arr[idx] = val."""
    return z3.Store(arr, idx, val)

# ---------------------------------------------------------------------------
# Tool registry  (eval_action)
# ---------------------------------------------------------------------------

_BUILTIN_TYPES_MAP = {
    "int": z3.IntSort(),
    "bool": z3.BoolSort(),
    "real": z3.RealSort(),
    "float": z3.RealSort(),
    "string": z3.StringSort(),
    "str": z3.StringSort(),
    "list[int]": array_sort(z3.IntSort()),
    "list[bool]": array_sort(z3.BoolSort()),
    "list[float]": array_sort(z3.RealSort()),
    "list[str]": array_sort(z3.StringSort()),
}

_BUILTIN_PYTYPE_MAP = {
    "int": int,
    "bool": bool,
    "real": float,
    "float": float,
    "string": str,
    "str": str,
    "list[int]": List[int],
    "list[bool]": List[bool],
    "list[float]": List[float],
    "list[str]": List[str],
}

def type_str_to_sort(
    type_str: str | type,
    custom_sorts: dict[str, z3.SortRef] | None = None,
) -> z3.SortRef:
    """Convert a human-readable type string to a z3 SortRef.

    Parameters
    ----------
    type_str : str | type
        One of the built-in type strings (``"int"``, ``"string"``,
        ``"array_int"``, ``"dict_real"``, …) or a name registered in
        *custom_sorts*.
    custom_sorts : dict[str, z3.SortRef] | None
        Optional mapping of custom type names to pre-built Z3 sorts (e.g.
        DatatypeSortRef instances created via ``to_z3_datatype``).  Looked up
        *after* the built-in types, with an exact case-sensitive match on the
        original *type_str* (before lowercasing).
    """
    # Custom sorts take priority over built-ins for exact-name matches
    if custom_sorts and type_str in custom_sorts:
        return custom_sorts[type_str]

    t = type_str.lower().strip()
    if t in _BUILTIN_TYPES_MAP:
        return _BUILTIN_TYPES_MAP[t]
    raise ValueError(f"Unknown type string: {type_str!r}")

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

        def noop() -> int:
            """A no-op tool that returns 0."""
            return 0
        noop_tool = tool_def_from_callable(noop, self, description="A no-op tool that always returns 0.")
        self.tools["noop"] = noop_tool.callable
        self.defs["noop"] = noop_tool

    def register(self, tool_def: ToolDef) -> None:
        self.tools[tool_def.name] = tool_def.callable
        self.defs[tool_def.name] = tool_def

    def update_typing_ctx(self, new_ctx: dict[type, z3.SortRef]) -> None:
        self.typing_ctx.update(new_ctx)        
    
    @property
    def nominal_ctx(self) -> dict[str, z3.SortRef]:
        """Return a mapping of type-name strings to Z3 sorts for the current typing context."""
        return {type_to_str(ty): sort for ty, sort in self.typing_ctx.items()} | _BUILTIN_TYPES_MAP

    @property
    def nominal_pyty_ctx(self) -> dict[str, type]:
        result = {type_to_str(ty): ty for ty in self.typing_ctx.keys()}
        # Also key by Z3 sort name so from_z3 can resolve Union/Optional sorts
        # by their Z3 name (e.g. "Union3_Foo_Bar_Baz") in addition to the DSL
        # type string (e.g. "Foo | Bar | Baz").
        for ty, sort in self.typing_ctx.items():
            if isinstance(sort, z3.SortRef):
                result.setdefault(sort.name(), ty)
        return result | _BUILTIN_PYTYPE_MAP

    @property
    def tool_defs(self) -> List[ToolDef]:
        return list(self.defs.values())
    
    def update_contract(self, tool: str | Callable, contract: ContractDef):
        """Update the contract for a registered tool."""
        if isinstance(tool, str):
            tool_name = tool
        else:
            # Look up the tool name by callable
            matches = [name for name, fn in self.tools.items() if fn == tool]
            if not matches:
                raise ValueError(f"Tool {tool} is not registered")
            elif len(matches) > 1:
                raise ValueError(f"Multiple tools match {tool}: {matches}")
            tool_name = matches[0]

        if tool_name not in self.defs:
            raise ValueError(f"Tool {tool_name} is not registered")

        self.defs[tool_name].contract_def = contract

    def eval_action(
        self,
        action: str,
        args: tuple[Val, ...],
    ) -> tuple[Val, None] | tuple[None, str]:
        logger.info(f"Evaluating action {action} with arguments {args}")
        fn = self.tools.get(action)
        if fn is None:
            return None, f"Unknown action: {action!r}"
        try:
            result = fn(*args)
            return result, None
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)
        

    def make_contract(
        self,
        fn: Callable | None = None,
        params: list[ParamDef] | None = None,
        result_type: str | type | None = None,
        param_types: dict[str, type] | None = None,
        pre: str | None = None,
        post: str | None = None,
    ) -> ContractDef:
        """Build a ContractDef, inferring params and result_type from *fn* when not provided.

        Parameters
        ----------
        fn : callable | None
            Optional callable to infer param names/types and return type from.
            Inference is skipped for any argument already supplied explicitly.
        params : list[ParamDef] | None
            Explicit parameter definitions; overrides inference entirely when provided.
        result_type : str | type | None
            Explicit return type; overrides inference when provided.
        param_types : dict[str, type] | None
            Per-parameter Python-type overrides applied during inference
            (e.g. ``{"amount": float}``).  Ignored when *params* is explicit.
        pre, post : str | None
            Precondition / postcondition DSL strings.  Default to ``"true"``.
        """
        overrides = param_types or {}
        if fn is not None and (params is None or result_type is None):
            try:
                hints = get_type_hints(fn)
            except Exception:
                hints = {}

            sig = inspect.signature(fn)
            type_map: dict[type, z3.SortRef] = {}

            if params is None:
                params = []
                for pname, _param in sig.parameters.items():
                    if pname in ("self", "cls"):
                        continue
                    if pname in overrides:
                        type_map[overrides[pname]] = _type_to_sort(overrides[pname], type_map)
                        ptype = overrides[pname]
                    elif pname in hints:
                        type_map[hints[pname]] = _type_to_sort(hints[pname], type_map)
                        ptype = hints[pname]
                    else:
                        ptype = Any
                    params.append(ParamDef(name=pname, type=ptype))

            if result_type is None:
                if "return" in hints:
                    type_map[hints["return"]] = _type_to_sort(hints["return"], type_map)
                    result_type = hints["return"]
                else:
                    result_type = Any

            custom_sorts = {cls: sort for cls, sort in type_map.items() if isinstance(sort, z3.SortRef)}
            self.update_typing_ctx(custom_sorts)

        contract_params = [ParamDef(name=p.name, type=p.type) for p in (params or [])]
        return ContractDef(
            params=contract_params,
            result_type=result_type,
            pre=pre if pre is not None else "true",
            post=post if post is not None else "true",
        )


# ---------------------------------------------------------------------------
# tool_def_from_callable
# ---------------------------------------------------------------------------

def tool_def_from_callable(
    fn: Callable[..., Val],
    tool_registry: ToolRegistry,
    *,
    name: str | None = None,
    description: str | None = None,
    param_types: dict[str, type] | None = None,
    result_type: type | None = None,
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
    param_types : dict[str, type] | None
        Explicit types keyed by parameter name, overriding
        annotation-based inference (e.g. ``{"amount": int}``).
    result_type : type | None
        Explicit type for the return value.  Inferred from the
        return annotation when not provided; defaults to ``int``.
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

    contract_source: str = "placeholder" if not (pre or post) else "explicit"
    contract_def = tool_registry.make_contract(
        fn, param_types=param_types, result_type=result_type, pre=pre, post=post
    )

    tool_def = ToolDef(
        name=tool_name,
        description=description,
        parameters=contract_def.params,
        callable=fn,
        contract_def=contract_def,
        intervention=intervention,
        contract_source=contract_source,
    )

    tool_registry.register(tool_def)
    return tool_def

def _to_z3_option(value, sort: z3.DatatypeSortRef) -> z3.ExprRef:
    if value is None:
        return sort.constructor(0)()
    else:
        inner_sort = sort.constructor(1).domain(0)
        return sort.constructor(1)(to_z3(value, inner_sort))

def _to_z3_tuple(value, sort: z3.DatatypeSortRef) -> z3.ExprRef:
    if not isinstance(value, tuple):
        raise TypeError(f"Cannot convert {value} to Tuple type in Z3")
    arity = sort.constructor(0).arity()
    if len(value) != arity:
        raise TypeError(f"{sort} expects {arity} elements, {value} gots {len(value)}")
    field_values = [
        to_z3(val_i, sort.constructor(0).domain(i)) for i, val_i in enumerate(value)
    ]
    return sort.constructor(0)(*field_values)

def _to_z3_either(value, sort: z3.DatatypeSortRef) -> z3.ExprRef:
    # Match the first successful constructor
    for i in range(sort.num_constructors()):
        try:
            inner_sort = sort.accessor(i, 0).range()
            return sort.constructor(i)(to_z3(value, inner_sort))
        except Exception:
            continue
    raise TypeError(f"Cannot convert {value} to a tagged union {sort}")

def solve_for_value(expr: z3.ExprRef) -> z3.ExprRef:
    expr = z3.simplify(expr)
    v = z3.Const("$__val__", expr.sort())
    with get_solver() as s:
        s.add(v == expr)
        if s.check() == z3.unsat:
            raise ValueError(f"Cannot solve for a value for {expr}")
        m = s.model()
        now_val = m[v]
        # Pin only FreshConst-introduced variables (names contain '!')
        # to their model values. These are implementation artifacts (e.g.
        # array bases from to_z3), not meaningful free variables.
        for d in m.decls():
            if d.name().startswith("arr!"):
                s.add(d() == m[d])
        s.add(v != now_val)
        if s.check() == z3.sat:
            raise ValueError(f"Expression {expr} is not fully solved; multiple possible values found: {now_val} and {s.model()[v]}")
        return now_val

def check_tauto(expr: z3.ExprRef) -> bool:
    if expr.sort() != z3.BoolSort():
        raise TypeError(f"Expression {expr} should have a boolean type, but got {expr.sort()}")
    expr = z3.simplify(expr)
    if z3.is_true(expr):
        return True
    with get_solver() as s:
        s.add(z3.Not(expr))
        return s.check() == z3.unsat

def to_z3(value: Any, sort: z3.SortRef) -> z3.ExprRef:
    if isinstance(value, z3.ExprRef):
        if value.sort() != sort:
            raise TypeError(f"Z3 expression {value} has sort {value.sort()}, expected {sort}")
        return value
    if sort == z3.BoolSort():
        return z3.BoolVal(bool(value))
    elif sort == z3.IntSort():
        return z3.IntVal(int(value))
    elif sort == z3.RealSort():
        return z3.RealVal(float(value))
    elif sort == z3.StringSort():
        return z3.StringVal(str(value))
    elif sort.kind() == z3.Z3_ARRAY_SORT:
        arr = z3.FreshConst(sort, prefix="arr")
        for k, v in value.items():
            arr = z3.Store(arr, to_z3(k, sort.domain()), to_z3(v, sort.range()))
        return z3.simplify(arr)
    elif sort.kind() == z3.Z3_SEQ_SORT:
        seq = z3.Empty(sort)
        for elem in value:
            seq = seq + z3.Unit(to_z3(elem, sort.basis()))
        return z3.simplify(seq)
    elif sort.kind() == z3.Z3_DATATYPE_SORT:
        sort: z3.DatatypeSortRef

        # Built-in sorts
        if sort.name().startswith("Optional"):
            return _to_z3_option(value, sort)
        if sort.name().startswith("Tuple"):
            return _to_z3_tuple(value, sort)
        if sort.name().startswith("Union"):
            return _to_z3_either(value, sort)
        
        # A custom data model: verify both type name and field count match the sort.
        if not _is_data_model(type(value)):
            raise ValueError(f"Expected a DataModel for datatype {sort.name()}, got {type(value)}")
        if type(value).__name__ != sort.name():
            raise TypeError(f"Python type {type(value).__name__!r} does not match Z3 sort {sort.name()!r}")
        constructor = sort.constructor(0)  # assume single constructor
        field_names = {fname for (fname, _) in _extract_fields(type(value))}
        if len(field_names) != constructor.arity():
            raise ValueError(f"Expected {constructor.arity()} fields for datatype {sort.name()}, got {len(field_names)}")
        # Create a constant of the datatype by passing the field values in order
        field_values = []
        for i in range(constructor.arity()):
            field_name = sort.accessor(0, i).name()
            if field_name not in field_names:
                raise ValueError(f"Missing field '{field_name}' for datatype {sort.name()}")
            field_sort = constructor.domain(i)
            field_values.append(to_z3(getattr(value, field_name), field_sort))
        return constructor(*field_values)
    else:
        raise TypeError(f"Unsupported sort for value {value} conversion to sort {sort}")
    
def from_z3(expr: z3.ExprRef, nominal_pyty_ctx: dict[str, type]) -> Val:
    """Convert a simplified z3 expression back to a Python value."""
    expr = solve_for_value(expr)
    if z3.is_int_value(expr):
        return expr.as_long()
    if z3.is_true(expr):
        return True
    if z3.is_false(expr):
        return False
    if z3.is_string_value(expr):
        return expr.as_string()
    if z3.is_rational_value(expr):
        return float(expr.as_fraction())
    if expr.sort().kind() == z3.Z3_DATATYPE_SORT:
        sort: z3.DatatypeSortRef = expr.sort()

        if sort.name().startswith("Optional"):
            # constructor(0) is None, constructor(1) is Some(value)
            recognizer_none = sort.recognizer(0)
            if check_tauto(recognizer_none(expr)):
                return None
            return from_z3(sort.accessor(1, 0)(expr), nominal_pyty_ctx)

        if sort.name().startswith("Tuple"):
            arity = sort.constructor(0).arity()
            return tuple(from_z3(sort.accessor(0, i)(expr), nominal_pyty_ctx) for i in range(arity))

        if sort.name().startswith("Union"):
            # Look up the Python Union type by Z3 sort name so we can recover
            # the concrete per-constructor Python type via get_args()[i].
            union_py_type = nominal_pyty_ctx.get(sort.name())
            py_args = get_args(union_py_type) if union_py_type is not None else []
            for i in range(sort.num_constructors()):
                if check_tauto(sort.recognizer(i)(expr)):
                    inner_expr = solve_for_value(sort.accessor(i, 0)(expr))
                    # When we know the concrete Python type for this constructor,
                    # use it directly — the inner Z3 sort name may map to the
                    # wrong Python type when multiple variants share the same sort.
                    if i < len(py_args) and _is_data_model(py_args[i]):
                        inner_sort: z3.DatatypeSortRef = inner_expr.sort()
                        field_values = {}
                        for j in range(inner_sort.constructor(0).arity()):
                            acc = inner_sort.accessor(0, j)
                            field_values[acc.name()] = from_z3(acc(inner_expr), nominal_pyty_ctx)
                        return make_value_for(field_values, py_args[i])
                    return from_z3(inner_expr, nominal_pyty_ctx)
            raise TypeError(f"Cannot determine active constructor for Union expr {expr}")

        # Custom data model
        if sort.name() not in nominal_pyty_ctx:
            raise TypeError(f"No Python type found for Z3 datatype {sort.name()}; available types: {', '.join(nominal_pyty_ctx.keys())}")
        constructor = sort.constructor(0)  # single constructor for data models
        field_values = {}
        for i in range(constructor.arity()):
            accessor = sort.accessor(0, i)
            field_name = accessor.name()
            field_expr = accessor(expr)
            field_values[field_name] = from_z3(field_expr, nominal_pyty_ctx)
        py_type = nominal_pyty_ctx[sort.name()]
        assert _is_data_model(py_type), f"Expected a data model type for Z3 datatype {sort.name()}, got {py_type}"
        # print(field_values, py_type)
        return make_value_for(field_values, py_type)
    if z3.is_array(expr):
        # Traverse nested Store(base, key, val) applications to collect entries.
        stores: list[tuple[z3.ExprRef, z3.ExprRef]] = []
        cur = expr
        while z3.is_app(cur) and cur.decl().kind() == z3.Z3_OP_STORE:
            stores.append((cur.arg(1), cur.arg(2)))
            cur = cur.arg(0)
        sort = expr.sort()
        arr_dict: dict[Any, Any] = {}
        for key_expr, val_expr in stores:
            arr_dict[from_z3(key_expr, nominal_pyty_ctx)] = from_z3(val_expr, nominal_pyty_ctx)
        return arr_dict
    if z3.is_seq(expr):
        elems = []
        for i in range(solve_for_value(z3.Length(expr)).as_long()):
            elems.append(from_z3(expr[i], nominal_pyty_ctx))
        return elems
    raise TypeError(f"Unsupported Z3 expression type for conversion: {expr} of sort {expr.sort()}")
    
def make_value_for(raw_value: Val, pyty: type):
    if _is_data_model(pyty):
        return pyty(**raw_value)  # type: ignore
    elif pyty in (int, float, str, bool):
        if pyty == str:
            assert raw_value.startswith("'") and raw_value.endswith("'"), f"String literal should begin and end with `'`"
            raw_value = raw_value[1:-1]
        return pyty(raw_value)
    elif get_origin(pyty) in (list, List):
        elem_type = get_args(pyty)[0] if get_args(pyty) else lambda x: x
        return [elem_type(elem) for elem in raw_value]
    elif get_origin(pyty) in (dict, Dict):
        if get_args(pyty):
            key_type, val_type = get_args(pyty)
            get_k = lambda k: make_value_for(k, key_type)
            get_v = lambda v: make_value_for(v, val_type)
        else:
            get_k, get_v = (lambda k: k, lambda v: v)
        py_value = {get_k(k): get_v(v) for k, v in raw_value.items()}
        return py_value
    elif get_origin(pyty) in (Union, UnionType):
        for arg in get_args(pyty):
            try:
                return make_value_for(raw_value, arg)
            except Exception:
                continue
        raise ValueError(f"Value {raw_value!r} does not match any type in {pyty}")
    elif get_origin(pyty) is Optional:
        inner_type = get_args(pyty)[0]
        if raw_value is None:
            return None
        return make_value_for(raw_value, inner_type)
    elif get_origin(pyty) in (tuple, Tuple):
        elem_types = get_args(pyty) if get_args(pyty) else ()
        if len(elem_types) != len(raw_value):
            raise ValueError(f"Expected {len(elem_types)} elements for tuple, got {len(raw_value)}")
        return tuple(make_value_for(elem, et) for elem, et in zip(raw_value, elem_types))
    elif get_origin(pyty) is Literal:
        literal_values = get_args(pyty) if get_args(pyty) else ()
        if raw_value not in literal_values:
            raise ValueError(f"Expected value in {literal_values} for Literal, got {raw_value!r}")
        return raw_value
    else:
        raise ValueError(f"Unsupported construction of {pyty!r} from value {raw_value}")
    
def eval_expr(expr_str: str, concrete_ctx: dict[str, Val], typing_ctx: dict[str, z3.SortRef], nominal_py_ctx: dict[str, type], sort_ctx: dict[str, z3.SortRef]) -> Val:
    """Evaluate a DSL expression string in the context of a given state."""
    # parse the expression with the typing context
    z3_expr = parse_expr(expr_str, typing_ctx, sort_ctx)
    # evaluate the expression using the current context
    subs = []
    for name, ty in typing_ctx.items():
        if name in concrete_ctx:
            subs.append((Var.z3_var(name, ty), to_z3(concrete_ctx[name], ty)))
    return from_z3(solve_for_value(z3.substitute(z3_expr, *subs)), nominal_py_ctx)


def compile_plan(
    plan_def: PlanDef,
    tool_registry: ToolRegistry,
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
    tool_registry : ToolRegistry
        The tool registry containing action implementations and contracts.
    """
    from anchor.plan.transition import Var as _Var
    from anchor.mcp.plan_builder import compile_contract

    tool_defs = tool_registry.tool_defs
    custom_sorts = tool_registry.nominal_ctx
    py_custom_sorts = tool_registry.nominal_pyty_ctx

    # ------------------------------------------------------------------
    # 1. Resolve variable sorts from plan_def.variables
    # ------------------------------------------------------------------
    var_sorts: dict[str, z3.SortRef] = {}
    var_py_types: dict[str, type] = {}
    vars_by_name: dict[str, _Var] = {}
    for vname, vtype in plan_def.variables.items():
        if isinstance(vtype, str):
            var_sorts[vname] = type_str_to_sort(vtype, custom_sorts)
            if vtype not in py_custom_sorts:
                raise ValueError(f"Missing py_type info of variable {vname}:{vtype}; available types: {', '.join(py_custom_sorts.keys())}")
            var_py_types[vname] = py_custom_sorts[vtype]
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
            contracts[tdef.name] = compile_contract(tdef.name, tdef.contract_def, custom_sorts)

    # ------------------------------------------------------------------
    # 3. Parse transition args: convert [{var: "x"}, {literal: 42}] → (Var, Val, ...)
    # ------------------------------------------------------------------
    transitions: list[Transition] = []
    typing_ctx: dict[str, dict[str, z3.SortRef]] = { s : {} for s in plan_def.states }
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

        if tdef.action not in contracts:
            from anchor.utils.exceptions import UnrecoverableError
            logger.error(f"Transition {tdef.src} --[{tdef.action}]--> {tdef.dst} has no registered contract; available contracts: {', '.join(contracts.keys())}")
            raise UnrecoverableError(
                f"Transition action {tdef.action!r} has no registered tool contract; cannot compile transition.\n"
                f"Fix: use one of the available tools: {', '.join(contracts.keys())}. Check spelling of the tool name."
            )

        # Guard and update start as strings; will be parsed iteratively.
        transitions.append(Transition(
            src=tdef.src,
            dst=tdef.dst,
            action=tdef.action,
            args=tuple(args), # compiled to Z3 below
            return_type=contracts[tdef.action].result.sort(),
            contract=contracts[tdef.action],
            raw_args=tuple(args),
            # Leave guard/update as defaults; parsed below.
        ))
        typing_ctx[tdef.dst] |= {
            transitions[-1].result_var_name(): transitions[-1].return_type
        }

    # Keep the raw DSL strings alongside each transition for deferred parsing.
    raw_guards: list[str | None] = [t.guard for t in plan_def.transitions]
    raw_updates: list[dict[str, str]] = [dict(t.update) for t in plan_def.transitions]
    args_processed_transitions = set()

    # ------------------------------------------------------------------
    # 4. Build initial state summary (Var → z3 constant)
    # ------------------------------------------------------------------
    states: dict[str, dict] = {s: {} for s in plan_def.states}
    init_state: dict[str, z3.ExprRef] = {}
    for vname, var in vars_by_name.items():
        if vname not in plan_def.initial_ctx:
            continue
        sort = var_sorts[vname]
        if sort.kind() == z3.Z3_ARRAY_SORT:
            init_state[vname] = z3.Array(vname, sort.domain(), sort.range())
        else:
            init_state[vname] = z3.Const(vname, sort)
    states[plan_def.initial_state] = init_state

    # ------------------------------------------------------------------
    # 5. Parse inputs from initial_ctx (Var → z3 ExprRef)
    # ------------------------------------------------------------------
    input_constraints: dict[str, z3.BoolRef] = {}
    initial_ctx: dict[str, Val] = {}
    if set(plan_def.initial_ctx.keys()) - set(vars_by_name.keys()):
        raise ValueError(f"Initial context contains variables not declared in plan_def.variables: {set(plan_def.initial_ctx.keys()) - set(vars_by_name.keys())}")
    for vname, raw_value in plan_def.initial_ctx.items():
        # construct python literals from values
        z3_value = parse_expr(str(raw_value), {}, custom_sorts)
        py_value = from_z3(z3_value, tool_registry.nominal_pyty_ctx)
        var = vars_by_name[vname]
        initial_ctx[vname] = py_value

        # create z3 assertion for the initial value (e.g. x == 42)
        z3_var = init_state[vname]
        sort = var_sorts[vname]
        input_constraints[vname] = (z3_var == z3_value)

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
        halting=set(plan_def.halting),
        input_constraints=input_constraints,
        concrete_initial_ctx=initial_ctx,
        tool_registry=tool_registry,
        sort_ctx=custom_sorts,
        typing_ctx=typing_ctx,  # also populated iteratively below
    )

    # ------------------------------------------------------------------
    # 7. Iterative type-context propagation and expression parsing
    # ------------------------------------------------------------------
    plan.typing_ctx |= {
        plan.initial_label: {vname: var_sorts[vname] for vname in initial_ctx.keys()} if plan.initial_label not in plan.typing_ctx
                        else {**plan.typing_ctx[plan.initial_label], **{vname: var_sorts[vname] for vname in initial_ctx.keys()}}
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
            # print(f"Processing state {s} with typing context: {plan.typing_ctx.get(s)}")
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
                            # print(f"Updated {s} ({t.src} -- {s}) ctx with {var}: {upd.sort()}")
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
                try:
                    if raw_guards[idx] is not None and isinstance(t.guard, z3.BoolRef) and z3.is_true(t.guard):
                        try:
                            t.guard = parse_expr(str(raw_guards[idx]), ctx, custom_sorts)
                            raw_guards[idx] = None  # mark as parsed
                            changed = True
                        except IncompleteContextError as exc:
                            # print(f"Cannot parse guard on {t.src}->{t.dst} yet due to incomplete context; need sorts for variables: {exc}")
                            pass  # retry on next iteration when more context is available

                    # Update and args
                    remaining: dict[str, str] = {}
                    for var_name, expr_str in raw_updates[idx].items():
                        contract = contracts.get(t.action)
                        if expr_str == "$__result__" and contract is not None:
                            # print(f"Using contract result sort for update of {var_name} on {t.src}->{t.dst}: {contract.result.sort()}")
                            t.update[var_name] = contract.result
                            changed = True
                        else:
                            try:
                                t.update[var_name] = parse_expr(str(expr_str), ctx | {'$__result__': contract.result.sort()}, custom_sorts)
                                changed = True
                            except IncompleteContextError as exc:
                                # print(f"Cannot parse update for variable '{var_name}' on {t.src}->{t.dst} yet due to incomplete context; need sorts for variables: {exc}")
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
                                processed_args.append(parse_expr(str(arg), ctx, custom_sorts))
                            except IncompleteContextError:
                                args_processed = False
                        if args_processed:
                            plan.transitions[idx].args = tuple(processed_args)
                            args_processed_transitions.add(idx)
                except SyntaxError as exc:
                    raise SyntaxError(
                        f"Error in transition {t.src} -> {t.dst} (action={t.action!r}): {exc}"
                    ) from exc
                except z3.Z3Exception as exc:
                    raise SyntaxError(
                        f"Type error in transition {t.src} -> {t.dst} (action={t.action!r}): {exc}"
                    ) from exc

                queue.append(t.dst)

    # ------------------------------------------------------------------
    # 8. Sanity check: no DSL strings remain unparsed; type compatible
    # ------------------------------------------------------------------
    for idx, t in enumerate(plan.transitions):
        if raw_guards[idx] is not None:
            raise ValueError(
                f"Unparsed guard on {t.src}->{t.dst}: {raw_guards[idx]}.\n"
                f"Fix: the guard references a variable that has no value at state '{t.src}'. "
                f"Declare it in the inputs block or assign it in an earlier state via an update expression."
            )
        if raw_updates[idx]:
            raise ValueError(
                f"Unparsed updates on {t.src}->{t.dst}: {raw_updates[idx]}.\n"
                f"Fix: the update expression references a variable that has no type at state '{t.src}'. "
                f"Ensure all variables used in the RHS are declared in inputs or assigned in a prior state."
            )
        if idx not in args_processed_transitions:
            raise ValueError(
                f"Unprocessed args on {t.src}->{t.dst}: {t.args}.\n"
                f"Fix: a call argument references a variable not yet available at state '{t.src}'. "
                f"Declare it in inputs or assign it in an earlier state before using it as an argument."
            )
    
        # then, check whether args match the sorts of parameters taken by the action
        contract = contracts.get(t.action)
        if contract is not None:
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

    plan.analyze()
    logger.info("Compilation succeeded...")

    return plan


# ---------------------------------------------------------------------------
# DSL text → PlanDef extraction
# ---------------------------------------------------------------------------

import re as _re


def _strip_comments(text: str) -> str:
    """Remove ``#``-style line comments (respecting single-quoted strings)."""
    lines = []
    for line in text.splitlines():
        in_str = False
        for i, ch in enumerate(line):
            if ch == "'":
                in_str = not in_str
            elif ch == "#" and not in_str:
                line = line[:i]
                break
        lines.append(line)
    return "\n".join(lines)


def _find_matching_brace(text: str, start: int) -> int:
    """Return index of the ``}`` matching the ``{`` at *text[start]*."""
    depth = 0
    in_str = False
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "'" and not in_str:
            in_str = True
        elif ch == "'" and in_str:
            in_str = False
        elif not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i
    raise ValueError(f"Unmatched '{{' at position {start}")


def _split_call_args(text: str) -> list[str]:
    """Split a comma-separated argument list, respecting nested parens/brackets."""
    args: list[str] = []
    depth = 0
    current: list[str] = []
    in_str = False
    for ch in text:
        if ch == "'" :
            in_str = not in_str
            current.append(ch)
        elif in_str:
            current.append(ch)
        elif ch in ("(", "[", "{"):
            depth += 1
            current.append(ch)
        elif ch in (")", "]", "}"):
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    tail = "".join(current).strip()
    if tail:
        args.append(tail)
    return args


def _parse_call_line(line: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse ``tool(arg, ...) [returns $__result__]`` after the ``call`` keyword.

    Returns ``(tool_name, args_list)`` where each arg is
    ``{"var": name}`` for bare identifiers or ``{"literal": expr_str}``
    otherwise.
    """
    text = line.strip()
    # Strip optional 'returns ...' suffix
    ret_match = _re.search(r"\)\s+returns\s+", text)
    if ret_match:
        text = text[: ret_match.end() - len(ret_match.group(0)) + 1]  # keep the ')'

    paren_open = text.index("(")
    tool_name = text[:paren_open].strip()
    paren_close = text.rindex(")")
    args_str = text[paren_open + 1 : paren_close].strip()

    args: list[dict[str, Any]] = []
    if args_str:
        for raw_arg in _split_call_args(args_str):
            raw_arg = raw_arg.strip()
            # A bare identifier (word chars only, no leading digit) → var reference
            if _re.fullmatch(r"[A-Za-z_]\w*", raw_arg):
                args.append({"var": raw_arg})
            else:
                args.append({"literal": raw_arg})
    return tool_name, args


def _parse_transition_body(
    src: str,
    guard: str | None,
    body: str,
) -> TransitionDef:
    """Extract a single :class:`TransitionDef` from one arm's body text."""
    action: str | None = None
    args: list[dict[str, Any]] = []
    update: dict[str, str] = {}
    dst: str | None = None

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("call "):
            action, args = _parse_call_line(line[5:])
        elif line.startswith("goto "):
            dst = line[5:].strip()
        else:
            # Update assignment: ``var = expr``
            # Match first '=' that is not part of '==', '>=', '<=', '!='
            m = _re.match(r"^([A-Za-z_]\w*)\s*=(?!=)\s*(.+)$", line)
            if m:
                update[m.group(1)] = m.group(2).strip()

    if dst is None:
        raise ValueError(
            f"Transition arm in state '{src}' is missing a 'goto' statement.\n"
            f"Fix: every transition body must end with 'goto <state_label>'. "
            f"Add a goto to specify the next state."
        )
    if action is None:
        action = "noop"

    return TransitionDef(
        src=src,
        dst=dst,
        action=action,
        args=args,
        guard=guard if guard else None,
        update=update,
    )


def _parse_state_block(
    state_name: str,
    body: str,
) -> list[TransitionDef]:
    """Parse a state block body into a list of :class:`TransitionDef`."""
    transitions: list[TransitionDef] = []
    pos = 0
    text = body

    while pos < len(text):
        # Skip whitespace
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break

        if text[pos] == "{":
            # Unconditional arm
            close = _find_matching_brace(text, pos)
            arm_body = text[pos + 1 : close]
            pos = close + 1
            transitions.append(_parse_transition_body(state_name, None, arm_body))
        else:
            # Guarded arm: ``guard_expr => { ... }``
            # Find the `` => `` delimiter (distinct from ``>=`` or ``<=``)
            arrow = text.find("=>", pos)
            if arrow == -1:
                break
            # Ensure this is really the arm arrow, not part of '>=' read backwards.
            # '=>' is '=' then '>'; '>=' is '>' then '='. So just check char before.
            guard_expr = text[pos:arrow].strip()
            pos = arrow + 2
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text) or text[pos] != "{":
                raise ValueError(
                    f"Expected '{{' after '=>' in state '{state_name}', got: {text[pos:pos+20]!r}"
                )
            close = _find_matching_brace(text, pos)
            arm_body = text[pos + 1 : close]
            pos = close + 1
            transitions.append(_parse_transition_body(state_name, guard_expr, arm_body))

    return transitions


def parse_plan(text: str) -> PlanDef:
    """Extract a :class:`PlanDef` from a plan written in the Anchor DSL.

    All expression strings (guards, updates, arguments, initial values)
    are kept as raw strings — :func:`compile_plan` handles parsing them.
    """
    text = _strip_comments(text)

    variables: dict[str, str] = {}
    initial_ctx: dict[str, Any] = {}
    accepting: list[str] = []
    halting: list[str] = []
    transitions: list[TransitionDef] = []
    state_order: list[str] = []  # tracks declaration order

    def _register_state(label: str) -> None:
        if label not in state_order:
            state_order.append(label)

    pos = 0
    while pos < len(text):
        # Skip whitespace
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break

        # --- terminal declarations: ``accepting <label>`` / ``halting <label>`` ---
        for keyword, target_list in [("accepting", accepting), ("halting", halting)]:
            if text[pos:].startswith(keyword) and (
                pos + len(keyword) < len(text) and text[pos + len(keyword)].isspace()
            ):
                rest_start = pos + len(keyword)
                eol = text.find("\n", rest_start)
                if eol == -1:
                    eol = len(text)
                label = text[rest_start:eol].strip()
                # Ensure this is not followed by '{' (which would be a state block
                # named e.g. "accepting_state").
                peek = eol
                while peek < len(text) and text[peek].isspace():
                    peek += 1
                if peek < len(text) and text[peek] == "{":
                    break  # not a terminal declaration — fall through to block parsing
                if label:
                    target_list.append(label)
                    _register_state(label)
                pos = eol
                break
        else:
            # --- block: ``name { ... }`` ---
            m = _re.match(r"([A-Za-z_]\w*)", text[pos:])
            if not m:
                pos += 1
                continue
            name = m.group(1)
            after_name = pos + m.end()
            # Skip whitespace to find '{'
            brace_pos = after_name
            while brace_pos < len(text) and text[brace_pos].isspace():
                brace_pos += 1
            if brace_pos >= len(text) or text[brace_pos] != "{":
                pos = after_name
                continue
            close = _find_matching_brace(text, brace_pos)
            body = text[brace_pos + 1 : close]
            pos = close + 1

            if name == "inputs":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    # ``name: type = expr``
                    colon = line.index(":")
                    var_name = line[:colon].strip()
                    rest = line[colon + 1 :]
                    # Split on first ' = ' (type never contains ' = ')
                    eq_match = _re.search(r"\s*=\s*", rest)
                    if eq_match is None:
                        raise ValueError(
                            f"Input variable '{var_name}' missing initial value.\n"
                            f"Fix: every input must have an initial value, e.g., '{var_name}: string = 'value''. "
                            f"Use the inputs block only for user-provided values."
                        )
                    type_str = rest[: eq_match.start()].strip()
                    expr_str = rest[eq_match.end() :].strip()
                    variables[var_name] = type_str
                    initial_ctx[var_name] = expr_str
            elif name == "vars":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    # ``name: type``
                    colon = line.index(":")
                    var_name = line[:colon].strip()
                    type_str = line[colon + 1 :].strip()
                    variables[var_name] = type_str
            else:
                # State block
                _register_state(name)
                for tdef in _parse_state_block(name, body):
                    _register_state(tdef.dst)
                    transitions.append(tdef)

    initial_state = state_order[0] if state_order else ""

    return PlanDef(
        states=state_order,
        initial_state=initial_state,
        accepting=accepting,
        halting=halting,
        variables=variables,
        transitions=transitions,
        initial_ctx=initial_ctx,
    )
