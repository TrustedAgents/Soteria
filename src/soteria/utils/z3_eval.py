"""Z3 ↔ Python value conversion and runtime evaluation.

Contains:
- type_to_str: Python type → DSL type string
- to_z3 / from_z3: Python ↔ Z3 expression conversion
- eval_z3: Runtime evaluator (extends from_z3 with UF concrete evaluation)
- solve_for_value / check_tauto: Solver-based helpers
- make_value_for: Construct Python data model instances from Z3 values
"""
from __future__ import annotations

from typing import Any, List, Dict, Literal, Optional, Tuple, Union, get_args, get_origin
from types import UnionType

import z3

from soteria.utils.z3_types import (
    is_list_sort, is_dict_sort, list_elems, list_len, list_elem_sort,
    dict_key_sort, dict_val_sort, _dict_vals, _dict_keys,
    get_solver, _apply_z3_lambda,
)
from soteria.utils.data_model_transformer import _type_to_sort, _extract_fields, _is_data_model

def type_to_str(ty: type) -> str:
    """Convert a Python type to a Soteria DSL type string.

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
        raise ValueError(f"Unsupported type for conversion to Soteria DSL: {ty!r}")


def _eval_list_arr(expr: z3.ExprRef, ctx: dict[str, type]) -> list:
    """Evaluate a ListArr expression to a Python list."""
    val = eval_z3(expr, ctx)
    if isinstance(val, list):
        return val
    raise TypeError(f"Expected list, got {type(val)} from {expr}")

def eval_z3(expr: z3.ExprRef, nominal_pyty_ctx: dict[str, type]) -> Any:
    """Evaluate a Z3 expression to a Python value.

    Extends ``from_z3`` with concrete evaluation of list HOF applications
    (seq_fold_left, seq_indexof) by walking the Z3 AST and computing
    in Python.  seq_map/seq_mapi use direct Lambda construction and are
    evaluated natively by ``from_z3`` via ``z3.simplify``.
    """
    expr = z3.simplify(expr)

    if not z3.is_app(expr):
        return from_z3(expr, nominal_pyty_ctx)

    decl = expr.decl()
    name = decl.name()

    # --- RecFunction applications (fold, count) ---

    if name.startswith("fold_") or name == "seq_fold_left":
        lam_expr = expr.arg(0)
        init_expr = expr.arg(1)
        elems_expr = expr.arg(2)
        n_expr = expr.arg(3)
        n = from_z3(z3.simplify(n_expr), nominal_pyty_ctx)
        acc = eval_z3(init_expr, nominal_pyty_ctx)
        acc_sort = init_expr.sort()
        elem_sort = elems_expr.sort().range()
        for i in range(n):
            z3_acc = to_z3(acc, acc_sort)
            z3_elem = z3.simplify(z3.Select(elems_expr, z3.IntVal(i)))
            z3_result = z3.simplify(_apply_z3_lambda(lam_expr, z3_acc, z3_elem))
            acc = eval_z3(z3_result, nominal_pyty_ctx)
        return acc

    if name.startswith("foldi_") or name == "seq_fold_lefti":
        lam_expr = expr.arg(0)
        init_expr = expr.arg(1)
        elems_expr = expr.arg(2)
        n_expr = expr.arg(3)
        n = from_z3(z3.simplify(n_expr), nominal_pyty_ctx)
        acc = eval_z3(init_expr, nominal_pyty_ctx)
        acc_sort = init_expr.sort()
        for i in range(n):
            z3_acc = to_z3(acc, acc_sort)
            z3_elem = z3.simplify(z3.Select(elems_expr, z3.IntVal(i)))
            z3_result = z3.simplify(_apply_z3_lambda(lam_expr, z3.IntVal(i), z3_acc, z3_elem))
            acc = eval_z3(z3_result, nominal_pyty_ctx)
        return acc

    if name.startswith("count_") or name == "seq_count":
        # count_<sort>(lam, elems_arr, n)
        lam_expr = expr.arg(0)
        elems_expr = expr.arg(1)
        n_expr = expr.arg(2)
        n = from_z3(z3.simplify(n_expr), nominal_pyty_ctx)
        count = 0
        for i in range(n):
            z3_elem = z3.simplify(z3.Select(elems_expr, z3.IntVal(i)))
            z3_result = z3.simplify(_apply_z3_lambda(lam_expr, z3_elem))
            if z3.is_true(z3_result):
                count += 1
        return count

    if name == "seq_indexof":
        s_expr, sub_expr, off_expr = expr.arg(0), expr.arg(1), expr.arg(2)
        py_list = _eval_list_arr(s_expr, nominal_pyty_ctx)
        sub = eval_z3(sub_expr, nominal_pyty_ctx)
        offset = eval_z3(off_expr, nominal_pyty_ctx)
        for i in range(offset, len(py_list)):
            if py_list[i] == sub:
                return i
        return -1

    # --- Not a recognized UF at the top level. ---
    # Check if the AST contains any nested UFs that need eval_z3.
    # If so, recursively evaluate each child, rebuild the expression
    # with ground Z3 values, and then delegate to from_z3.
    if z3.is_app(expr) and expr.num_args() > 0 and _contains_eval_uf(expr):
        new_children = []
        for child in expr.children():
            py_val = eval_z3(child, nominal_pyty_ctx)
            new_children.append(to_z3(py_val, child.sort()))
        rebuilt = decl(*new_children)
        return from_z3(z3.simplify(rebuilt), nominal_pyty_ctx)

    return from_z3(expr, nominal_pyty_ctx)


_EVAL_UF_PREFIXES = ("fold_", "foldi_", "count_")


def _contains_eval_uf(expr: z3.ExprRef) -> bool:
    """Return True if *expr* contains any UF application that eval_z3 handles."""
    worklist = [expr]
    seen: set[int] = set()
    while worklist:
        e = worklist.pop()
        eid = e.get_id()
        if eid in seen:
            continue
        seen.add(eid)
        if z3.is_app(e):
            n = e.decl().name()
            if n == "seq_indexof" or any(n.startswith(p) for p in _EVAL_UF_PREFIXES):
                return True
            worklist.extend(e.children())
    return False

def _to_z3_option(value, sort: z3.DatatypeSortRef) -> z3.ExprRef:
    if value is None:
        return sort.constructor(0)()
    else:
        inner_sort = sort.constructor(1).domain(0)
        return sort.constructor(1)(to_z3(value, inner_sort))

def _to_z3_tuple(value, sort: z3.DatatypeSortRef) -> z3.ExprRef:
    if not isinstance(value, (tuple, list)):
        # Accept any iterable sequence (e.g. list returned by a tool)
        try:
            value = tuple(value)
        except TypeError:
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

def _collect_arr_consts(expr: z3.ExprRef) -> list[z3.ExprRef]:
    """Collect all FreshConst array bases (``arr!N``) reachable in *expr*."""
    seen: set[int] = set()
    result: list[z3.ExprRef] = []
    worklist = [expr]
    while worklist:
        e = worklist.pop()
        eid = e.get_id()
        if eid in seen:
            continue
        seen.add(eid)
        if z3.is_const(e) and e.decl().name().startswith("arr!"):
            result.append(e)
        elif z3.is_app(e):
            worklist.extend(e.children())
    return result


def solve_for_value(expr: z3.ExprRef, check_unique: bool = True) -> z3.ExprRef:
    """Solve for a concrete value of *expr*.

    Parameters
    ----------
    expr:
        The Z3 expression to evaluate.
    check_unique:
        When ``True`` (default), a second solver call verifies that the
        returned value is the *only* satisfying assignment.  This is the
        safe default for verification paths.  Set to ``False`` in runtime
        evaluation contexts where the state is already concrete — this
        halves the number of solver invocations per call.
    """
    expr = z3.simplify(expr)
    v = z3.Const("$__val__", expr.sort())
    with get_solver() as s:
        s.add(v == expr)
        if s.check() == z3.unsat:
            raise ValueError(f"Cannot solve for a value for {expr}")
        m = s.model()
        now_val = m[v]
        # Pin FreshConst-introduced array bases (names starting with
        # "arr!") to their model values.  These are implementation
        # artifacts from to_z3, not meaningful free variables.
        # We collect them from the *expression* rather than m.decls()
        # because the model may not list constants that appear only
        # inside composite values.
        # Pin FreshConst array bases so the uniqueness check treats
        # them as fixed.  Collect from both m.decls() and the AST of
        # now_val (the model may omit constants that only appear inside
        # composite values).
        arr_consts = _collect_arr_consts(now_val)
        if check_unique:
            for c in arr_consts:
                s.add(c == m.eval(c, model_completion=True))
            for d in m.decls():
                if d.name().startswith("arr!"):
                    s.add(d() == m[d])
            s.add(v != now_val)
            if s.check() == z3.sat:
                raise ValueError(f"Expression {expr} is not fully solved; multiple possible values found: {now_val} and {s.model()[v]}")
        # Substitute array bases with their concrete model values so
        # the returned expression is fully ground.  Without this,
        # nested calls to solve_for_value would re-interpret these
        # free variables with arbitrary assignments.
        if arr_consts:
            arr_subs = [(c, m.eval(c, model_completion=True)) for c in arr_consts]
            now_val = z3.simplify(z3.substitute(now_val, *arr_subs))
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
    """Convert a concrete Python value to a Z3 expression of the given sort.

    .. note::

       Custom datatype sorts require *value* to be a data-model instance
       (Pydantic ``BaseModel`` or ``dataclass``) — raw ``dict`` values are
       **not** coerced automatically.  Callers that deal with JSON-origin
       dicts (e.g. the trace evaluator) must coerce them to the appropriate
       model type before calling this function.
    """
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
    elif is_dict_sort(sort):
        ks = dict_key_sort(sort)
        vs = dict_val_sort(sort)
        vals_arr_sort = z3.ArraySort(ks, vs)
        # Use a fixed-name constant so that two to_z3 calls on dicts of
        # the same sort produce the same default, making Array equality
        # provable by the solver for concrete values.
        vals_arr = z3.Const(f"__dv_{sort}", vals_arr_sort)
        keys_arr = z3.K(ks, z3.BoolVal(False))  # all-false initially
        for k, v in value.items():
            zk = to_z3(k, ks)
            vals_arr = z3.Store(vals_arr, zk, to_z3(v, vs))
            keys_arr = z3.Store(keys_arr, zk, z3.BoolVal(True))
        mk = sort.constructor(0)
        return z3.simplify(mk(vals_arr, keys_arr))
    elif is_list_sort(sort):
        es = list_elem_sort(sort)
        elems_arr_sort = z3.ArraySort(z3.IntSort(), es)
        elems_arr = z3.Const(f"__le_{sort}", elems_arr_sort)
        for i, elem in enumerate(value):
            elems_arr = z3.Store(elems_arr, z3.IntVal(i), to_z3(elem, es))
        mk = sort.constructor(0)
        return z3.simplify(mk(elems_arr, z3.IntVal(len(value))))
    elif sort.kind() == z3.Z3_DATATYPE_SORT:
        sort: z3.DatatypeSortRef

        # Built-in sorts
        if sort.name().startswith("Optional"):
            return _to_z3_option(value, sort)
        if sort.name().startswith("Tuple"):
            return _to_z3_tuple(value, sort)
        if sort.name().startswith("Union"):
            return _to_z3_either(value, sort)

        # PResult_<plan>: compiler-generated tagged union for sub-plan results.
        # Constructor layout: accepted(out₁, …) | halted()
        if sort.name().startswith("PResult_"):
            # halted() — None maps to the zero-arity constructor
            if value is None:
                for i in range(sort.num_constructors()):
                    if sort.constructor(i).arity() == 0:
                        return sort.constructor(i)()
                raise ValueError(f"No zero-arity constructor in {sort.name()} for None value")
            # accepted(out₁, …) — single value or tuple of values
            for i in range(sort.num_constructors()):
                ctor = sort.constructor(i)
                if ctor.arity() == 0:
                    continue
                if ctor.arity() == 1:
                    return ctor(to_z3(value, ctor.domain(0)))
                if not isinstance(value, tuple):
                    raise TypeError(f"Expected tuple for {sort.name()} constructor with arity {ctor.arity()}, got {type(value)}")
                return ctor(*(to_z3(v, ctor.domain(j)) for j, v in enumerate(value)))
            raise ValueError(f"No matching constructor in {sort.name()} for value {value!r}")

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
        # Fields named 'name' are stored as '_{TypeName}_name' in Z3 to
        # avoid collision with DatatypeSortRef.name().
        _renamed_prefix = f"_{sort.name()}_name"
        field_values = []
        for i in range(constructor.arity()):
            z3_fname = sort.accessor(0, i).name()
            py_fname = "name" if z3_fname == _renamed_prefix else z3_fname
            if py_fname not in field_names:
                raise ValueError(f"Missing field '{z3_fname}' for datatype {sort.name()}")
            field_sort = constructor.domain(i)
            field_values.append(to_z3(getattr(value, py_fname), field_sort))
        return constructor(*field_values)
    else:
        raise TypeError(f"Unsupported sort for value {value} conversion to sort {sort}")
    
def _is_dt_constructor(expr: z3.ExprRef) -> bool:
    """True when *expr* is a datatype constructor application."""
    return z3.is_app(expr) and expr.decl().kind() == z3.Z3_OP_DT_CONSTRUCTOR


def _datatype_field_values(
    expr: z3.ExprRef,
    sort: z3.DatatypeSortRef,
    ctor_idx: int,
    nominal_pyty_ctx: dict[str, type],
) -> dict[str, Val]:
    """Extract field-name → Python-value dict from a datatype expression.

    Uses direct AST children when *expr* is in constructor form,
    falling back to accessor applications otherwise.
    """
    ctor = sort.constructor(ctor_idx)
    field_values: dict[str, Val] = {}
    use_ast = _is_dt_constructor(expr) and expr.decl() == ctor
    # Fields named 'name' are stored as '_{TypeName}_name' in Z3.
    # Map back to the Python field name for make_value_for.
    _renamed_prefix = f"_{sort.name()}_name"
    for j in range(ctor.arity()):
        z3_fname = sort.accessor(ctor_idx, j).name()
        py_fname = "name" if z3_fname == _renamed_prefix else z3_fname
        child = expr.arg(j) if use_ast else sort.accessor(ctor_idx, j)(expr)
        field_values[py_fname] = from_z3(child, nominal_pyty_ctx)
    return field_values


def from_z3(expr: z3.ExprRef, nominal_pyty_ctx: dict[str, type]) -> Val:
    """Convert a Z3 expression back to a Python value.

    Prefers direct AST walking after ``z3.simplify`` to avoid sending
    expressions with free array bases (``arr!N``) through the solver,
    which can introduce spurious Store entries.  Falls back to
    ``solve_for_value`` only for opaque expressions that
    ``z3.simplify`` cannot reduce to a walkable form.
    """
    expr = z3.simplify(expr)

    # --- Leaf values ---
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

    # --- Datatypes ---
    if expr.sort().kind() == z3.Z3_DATATYPE_SORT:
        sort: z3.DatatypeSortRef = expr.sort()
        is_ctor = _is_dt_constructor(expr)

        if sort.name().startswith("Optional"):
            # constructor(0) = None, constructor(1) = Some(value)
            if is_ctor:
                if expr.decl() == sort.constructor(0):
                    return None
                return from_z3(expr.arg(0), nominal_pyty_ctx)
            if check_tauto(sort.recognizer(0)(expr)):
                return None
            return from_z3(sort.accessor(1, 0)(expr), nominal_pyty_ctx)

        if sort.name().startswith("Tuple"):
            arity = sort.constructor(0).arity()
            if is_ctor:
                return tuple(from_z3(expr.arg(i), nominal_pyty_ctx) for i in range(arity))
            return tuple(from_z3(sort.accessor(0, i)(expr), nominal_pyty_ctx) for i in range(arity))

        if sort.name().startswith("Union"):
            union_py_type = nominal_pyty_ctx.get(sort.name())
            py_args = get_args(union_py_type) if union_py_type is not None else []

            def _union_inner(i: int, inner_expr: z3.ExprRef) -> Val:
                inner_expr = z3.simplify(inner_expr)
                if i < len(py_args) and _is_data_model(py_args[i]):
                    inner_sort: z3.DatatypeSortRef = inner_expr.sort()
                    fv = _datatype_field_values(inner_expr, inner_sort, 0, nominal_pyty_ctx)
                    return make_value_for(fv, py_args[i])
                return from_z3(inner_expr, nominal_pyty_ctx)

            if is_ctor:
                for i in range(sort.num_constructors()):
                    if expr.decl() == sort.constructor(i):
                        return _union_inner(i, expr.arg(0))
            for i in range(sort.num_constructors()):
                if check_tauto(sort.recognizer(i)(expr)):
                    return _union_inner(i, sort.accessor(i, 0)(expr))
            raise TypeError(f"Cannot determine active constructor for Union expr {expr}")

        # PResult_<plan>: compiler-generated tagged union for sub-plan results.
        # Constructor layout: accepted(out₁, …) | halted()
        if sort.name().startswith("PResult_"):
            if is_ctor:
                for i in range(sort.num_constructors()):
                    if expr.decl() == sort.constructor(i):
                        n = expr.num_args()
                        if n == 0:
                            return None
                        if n == 1:
                            return from_z3(expr.arg(0), nominal_pyty_ctx)
                        return tuple(from_z3(expr.arg(j), nominal_pyty_ctx) for j in range(n))
            for i in range(sort.num_constructors()):
                if check_tauto(sort.recognizer(i)(expr)):
                    ctor = sort.constructor(i)
                    if ctor.arity() == 0:
                        return None
                    if ctor.arity() == 1:
                        return from_z3(sort.accessor(i, 0)(expr), nominal_pyty_ctx)
                    return tuple(
                        from_z3(sort.accessor(i, j)(expr), nominal_pyty_ctx)
                        for j in range(ctor.arity())
                    )
            raise TypeError(f"Cannot determine active constructor for PResult expr {expr}")

        # --- DictMap (two-array finite map) ---
        if is_dict_sort(sort):
            vals_arr = z3.simplify(_dict_vals(expr))
            keys_arr = z3.simplify(_dict_keys(expr))
            # Walk the Store chain on the keys array to find present keys
            result_dict: dict[Any, Any] = {}
            cur = keys_arr
            while z3.is_app(cur) and cur.decl().kind() == z3.Z3_OP_STORE:
                key_expr = cur.arg(1)
                # Only include if the store wrote True
                flag = z3.simplify(cur.arg(2))
                if z3.is_true(flag):
                    py_key = from_z3(key_expr, nominal_pyty_ctx)
                    py_val = from_z3(
                        z3.simplify(z3.Select(vals_arr, key_expr)),
                        nominal_pyty_ctx,
                    )
                    result_dict.setdefault(py_key, py_val)
                cur = cur.arg(0)
            return result_dict

        # --- ListArr (Array + length) ---
        if is_list_sort(sort):
            elems_arr = z3.simplify(list_elems(expr))
            length_expr = z3.simplify(list_len(expr))
            length = solve_for_value(length_expr, check_unique=False).as_long()
            return [
                from_z3(
                    z3.simplify(z3.Select(elems_arr, z3.IntVal(i))),
                    nominal_pyty_ctx,
                )
                for i in range(length)
            ]

        # Custom data model
        if sort.name() not in nominal_pyty_ctx:
            raise TypeError(
                f"No Python type found for Z3 datatype {sort.name()}; "
                f"available types: {', '.join(nominal_pyty_ctx.keys())}"
            )
        py_type = nominal_pyty_ctx[sort.name()]
        assert _is_data_model(py_type), (
            f"Expected a data model type for Z3 datatype {sort.name()}, got {py_type}"
        )
        field_values = _datatype_field_values(expr, sort, 0, nominal_pyty_ctx)
        return make_value_for(field_values, py_type)

    # --- Opaque expression: need the solver ---
    solved = solve_for_value(expr, check_unique=False)
    if solved.eq(expr):
        raise TypeError(
            f"Unsupported Z3 expression type for conversion: "
            f"{expr} of sort {expr.sort()}"
        )
    return from_z3(solved, nominal_pyty_ctx)
    
def make_value_for(raw_value: Val, pyty: type):
    if _is_data_model(pyty):
        return pyty(**raw_value)  # type: ignore
    elif pyty in (int, float, str, bool):
        if pyty == str and isinstance(raw_value, str):
            # Strip DSL-style quotes if present, otherwise return as-is
            if raw_value.startswith("'") and raw_value.endswith("'") and len(raw_value) >= 2:
                raw_value = raw_value[1:-1]
        return pyty(raw_value)
    elif get_origin(pyty) in (list, List) or pyty is list:
        if get_args(pyty):
            elem_type = get_args(pyty)[0]
            return [make_value_for(elem, elem_type) for elem in raw_value]
        return list(raw_value)
    elif get_origin(pyty) in (dict, Dict) or pyty is dict:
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
    

def eval_expr(expr_str: str, concrete_ctx: dict[str, 'Val'], typing_ctx: dict[str, z3.SortRef], nominal_py_ctx: dict[str, type], sort_ctx: dict[str, z3.SortRef]) -> 'Val':
    """Evaluate a DSL expression string in the context of a given state."""
    from soteria.utils.expr_parser import parse_expr
    from soteria.plan.transition import Var
    z3_expr = parse_expr(expr_str, typing_ctx, sort_ctx)
    subs = []
    for name, ty in typing_ctx.items():
        if name in concrete_ctx:
            subs.append((Var.z3_var(name, ty), to_z3(concrete_ctx[name], ty)))
    return eval_z3(z3.simplify(z3.substitute(z3_expr, *subs)), nominal_py_ctx)


