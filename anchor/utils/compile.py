"""Utility helpers for constructing Anchor API objects from Python callables."""

from __future__ import annotations

import inspect
from typing import Any, Callable, List, Dict, Literal, Optional, Tuple, Union, get_args, get_origin, get_type_hints
from types import UnionType

from loguru import logger
import z3
import traceback

from anchor.utils.data_model_transformer import _type_to_sort, to_z3_datatype, _extract_fields, _is_data_model
from anchor.mcp.schemas import ContractDef, ParamDef, PlanDef, SubPlanCallDef, ToolDef, ContractDef, TransitionDef
from anchor.utils.expr_parser import parse_expr, parse_expr_with_axioms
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


def reset_solver() -> None:
    """Reset the global Z3 solver to reclaim memory between tasks.

    Call this between independent verification runs to prevent Z3
    internal state from accumulating and eventually causing a crash.
    """
    global _solver
    _solver.reset()
    _solver.set("timeout", 5000)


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
# List / dictionary sort factories and operations
#
# Both lists and dicts are modelled as Z3 Datatypes wrapping native Arrays
# so that the solver can use the efficient Array decision procedure.
#
#   ListArr_T   = { mk_list(list_elems: Array(Int, T), list_len: Int) }
#   DictMap_K_V = { mk_dict(dict_vals: Array(K, V), dict_keys: Array(K, Bool)) }
# ---------------------------------------------------------------------------

import re

_list_arr_sorts: dict[str, z3.DatatypeSortRef] = {}
_dict_map_sorts: dict[tuple, z3.DatatypeSortRef] = {}


def _sanitize_sort_name(sort: z3.SortRef) -> str:
    """Return a Z3-identifier-safe name for *sort*."""
    return re.sub(r"[^A-Za-z0-9_]", "_", str(sort))


# ---- List (Array + length) ------------------------------------------------

def _list_arr_sort(elem_sort: z3.SortRef) -> z3.DatatypeSortRef:
    """Get or create the ListArr Datatype for a given element sort."""
    key = str(elem_sort)
    if key in _list_arr_sorts:
        return _list_arr_sorts[key]
    es = _sanitize_sort_name(elem_sort)
    dt = z3.Datatype(f"ListArr_{es}")
    dt.declare(
        "mk_list",
        ("list_elems", z3.ArraySort(z3.IntSort(), elem_sort)),
        ("list_len", z3.IntSort()),
    )
    sort = dt.create()
    _list_arr_sorts[key] = sort
    return sort


def list_sort(elem: z3.SortRef = None) -> z3.SortRef:
    """Z3 DatatypeSort for lists: ListArr(Array(Int, T), Int)."""
    if elem is None:
        elem = z3.IntSort()
    return _list_arr_sort(elem)


# Keep old name as alias for callers that still reference array_sort
array_sort = list_sort


def is_list_sort(sort: z3.SortRef) -> bool:
    """Return True if *sort* is a ListArr sort."""
    return (
        isinstance(sort, z3.DatatypeSortRef)
        and sort.name().startswith("ListArr_")
    )


def list_elem_sort(sort: z3.SortRef) -> z3.SortRef:
    """Extract the element sort from a ListArr sort."""
    # list_elems accessor has range Array(Int, T) → .range() is T
    return sort.accessor(0, 0).range().range()


def list_elems(l: z3.ExprRef) -> z3.ArrayRef:
    """Project the backing Array(Int, T) from a ListArr expression."""
    return l.sort().accessor(0, 0)(l)


def list_len(l: z3.ExprRef) -> z3.ArithRef:
    """Project the length Int from a ListArr expression."""
    return l.sort().accessor(0, 1)(l)


def list_get(l: z3.ExprRef, i: z3.ExprRef) -> z3.ExprRef:
    """Read element at index *i*.  O(1) via native Array Select."""
    return z3.Select(list_elems(l), i)


def list_append(l: z3.ExprRef, v: z3.ExprRef) -> z3.ExprRef:
    """Return a new ListArr with *v* appended."""
    mk = l.sort().constructor(0)
    elems = list_elems(l)
    length = list_len(l)
    return mk(z3.Store(elems, length, v), length + 1)


def list_concat(l1: z3.ExprRef, l2: z3.ExprRef) -> z3.ExprRef:
    """Concatenate two ListArr values."""
    mk = l1.sort().constructor(0)
    e1, n1 = list_elems(l1), list_len(l1)
    e2, n2 = list_elems(l2), list_len(l2)
    i = z3.FreshInt("ci")
    merged = z3.Lambda([i], z3.If(i < n1, z3.Select(e1, i), z3.Select(e2, i - n1)))
    return mk(merged, n1 + n2)


# ---- Dict (two parallel Arrays) -------------------------------------------

def _dict_map_sort(key_sort: z3.SortRef, val_sort: z3.SortRef) -> z3.DatatypeSortRef:
    """Get or create the DictMap Datatype for (key_sort → val_sort)."""
    cache_key = (str(key_sort), str(val_sort))
    if cache_key in _dict_map_sorts:
        return _dict_map_sorts[cache_key]
    ks = _sanitize_sort_name(key_sort)
    vs = _sanitize_sort_name(val_sort)
    dt = z3.Datatype(f"DictMap_{ks}_{vs}")
    dt.declare(
        "mk_dict",
        ("dict_vals", z3.ArraySort(key_sort, val_sort)),
        ("dict_keys", z3.ArraySort(key_sort, z3.BoolSort())),
    )
    sort = dt.create()
    _dict_map_sorts[cache_key] = sort
    return sort


def dict_sort(key: z3.SortRef = None, val: z3.SortRef = None) -> z3.SortRef:
    """Z3 DatatypeSort for finite maps: DictMap(Array(K,V), Array(K,Bool))."""
    if key is None:
        key = z3.StringSort()
    if val is None:
        val = z3.IntSort()
    return _dict_map_sort(key, val)


def is_dict_sort(sort: z3.SortRef) -> bool:
    """Return True if *sort* is a DictMap sort."""
    return (
        isinstance(sort, z3.DatatypeSortRef)
        and sort.name().startswith("DictMap_")
    )


def dict_key_sort(sort: z3.SortRef) -> z3.SortRef:
    """Extract the key sort K from DictMap(Array(K,V), Array(K,Bool))."""
    return sort.accessor(0, 0).range().domain()


def dict_val_sort(sort: z3.SortRef) -> z3.SortRef:
    """Extract the value sort V from DictMap(Array(K,V), Array(K,Bool))."""
    return sort.accessor(0, 0).range().range()


def _dict_vals(d: z3.ExprRef) -> z3.ArrayRef:
    """Project the value array from a DictMap expression."""
    return d.sort().accessor(0, 0)(d)


def _dict_keys(d: z3.ExprRef) -> z3.ArrayRef:
    """Project the key-presence array from a DictMap expression."""
    return d.sort().accessor(0, 1)(d)


def dict_get(d: z3.ExprRef, key: z3.ExprRef) -> z3.ExprRef:
    """Look up *key* in a DictMap.  O(1) via native Array Select."""
    return z3.Select(_dict_vals(d), key)


def dict_put(d: z3.ExprRef, key: z3.ExprRef, val: z3.ExprRef) -> z3.ExprRef:
    """Return a new DictMap with *key* → *val* added/updated."""
    mk = d.sort().constructor(0)
    return mk(
        z3.Store(_dict_vals(d), key, val),
        z3.Store(_dict_keys(d), key, z3.BoolVal(True)),
    )


def has_key(d: z3.ExprRef, key: z3.ExprRef) -> z3.BoolRef:
    """Return a Bool: whether *key* is present in the DictMap."""
    return z3.Select(_dict_keys(d), key)


def dict_remove(d: z3.ExprRef, key: z3.ExprRef) -> z3.ExprRef:
    """Return a new DictMap with *key* removed (marked absent)."""
    mk = d.sort().constructor(0)
    return mk(_dict_vals(d), z3.Store(_dict_keys(d), key, z3.BoolVal(False)))


def dict_get_or(d: z3.ExprRef, key: z3.ExprRef, default: z3.ExprRef) -> z3.ExprRef:
    """Return ``d[key]`` if present, otherwise *default*."""
    return z3.If(has_key(d, key), dict_get(d, key), default)


def dict_keys_subset(d1: z3.ExprRef, d2: z3.ExprRef) -> z3.BoolRef:
    """``True`` if every key present in *d1* is also present in *d2*.

    Useful for "modification preserves all original keys".
    """
    ks = dict_key_sort(d1.sort())
    k = z3.FreshConst(ks, "kss")
    return z3.ForAll([k], z3.Implies(has_key(d1, k), has_key(d2, k)))


# ---- Additional list helpers -----------------------------------------------

def list_set(l: z3.ExprRef, i: z3.ExprRef, v: z3.ExprRef) -> z3.ExprRef:
    """Return a new ListArr with element at index *i* replaced by *v*.

    Length is preserved.  Useful for "modify one element in-place".
    """
    mk = l.sort().constructor(0)
    return mk(z3.Store(list_elems(l), i, v), list_len(l))


def list_last(l: z3.ExprRef) -> z3.ExprRef:
    """Last element.  ``list_get(l, list_len(l) - 1)``."""
    return list_get(l, list_len(l) - 1)


def list_head(l: z3.ExprRef) -> z3.ExprRef:
    """First element.  ``list_get(l, 0)``."""
    return list_get(l, z3.IntVal(0))


def list_reverse(l: z3.ExprRef) -> z3.ExprRef:
    """Return a reversed ListArr.  Fully defined via Lambda — the solver
    natively knows ``list_get(reverse(l), i) == list_get(l, len-1-i)``.
    """
    mk = l.sort().constructor(0)
    elems = list_elems(l)
    length = list_len(l)
    i = z3.FreshInt("ri")
    return mk(z3.Lambda([i], z3.Select(elems, length - 1 - i)), length)


def list_distinct(l: z3.ExprRef) -> z3.BoolRef:
    """``True`` if all elements are pairwise distinct.

    Useful for "no duplicate passengers", "all reservation IDs are unique".
    Encoded as ``ForAll(i, j, 0<=i<j<len => elems[i] != elems[j])``.
    """
    elems = list_elems(l)
    length = list_len(l)
    i = z3.FreshInt("di")
    j = z3.FreshInt("dj")
    return z3.ForAll(
        [i, j],
        z3.Implies(
            z3.And(0 <= i, i < j, j < length),
            z3.Select(elems, i) != z3.Select(elems, j),
        ),
    )


def list_subset(l1: z3.ExprRef, l2: z3.ExprRef) -> z3.BoolRef:
    """``True`` if every element of *l1* appears in *l2* (as a set).

    Useful for "cannot remove items — old items must still be present".
    """
    e1, n1 = list_elems(l1), list_len(l1)
    e2, n2 = list_elems(l2), list_len(l2)
    i = z3.FreshInt("si")
    j = z3.FreshInt("sj")
    return z3.ForAll(
        [i],
        z3.Implies(
            z3.And(i >= 0, i < n1),
            z3.Exists([j], z3.And(j >= 0, j < n2, z3.Select(e2, j) == z3.Select(e1, i))),
        ),
    )


# ---------------------------------------------------------------------------
# List higher-order operations
#
# Fully-defined (solver sees element-wise semantics via Array Lambda):
#   seq_map   — mk_list(Lambda([i], lam(elems[i])), len)
#   seq_mapi  — mk_list(Lambda([i], lam(i, elems[i])), len)
#
# Axiomatized UFs (solver can reason via specification constraints):
#   seq_fold_left / seq_fold_lefti — recursive specification
#   seq_count   — recursive specification
#   seq_indexof — first-occurrence specification
#
# Each axiomatized UF constructor returns (expr, axioms: list[BoolRef]).
# The caller must assert axioms in any solver context where the expression
# participates in verification.
#
# Concrete evaluation of all operations is handled by ``eval_z3``.
# ---------------------------------------------------------------------------

_list_uf_cache: dict[str, z3.FuncDeclRef] = {}


def _get_list_uf(
    name: str, *sorts: z3.SortRef
) -> z3.FuncDeclRef:
    """Declare (or retrieve) an uninterpreted function ``name`` with given signature."""
    key = name + ":" + ",".join(str(s) for s in sorts)
    if key not in _list_uf_cache:
        _list_uf_cache[key] = z3.Function(name, *sorts)
    return _list_uf_cache[key]


# ---- Fully-defined: seq_map / seq_mapi ------------------------------------

def list_map_expr(
    lam: z3.ExprRef, s: z3.ExprRef, result_elem_sort: z3.SortRef,
) -> z3.ExprRef:
    """Build ``seq_map(lam, s)`` as a fully-defined ListArr.

    Result: ``mk_list(Lambda([i], lam(elems[i])), len(s))``.
    The solver natively knows: ``list_get(result, i) == lam(list_get(s, i))``.
    """
    result_ls = list_sort(result_elem_sort)
    mk = result_ls.constructor(0)
    elems = list_elems(s)
    i = z3.FreshInt("mi")
    mapped_arr = z3.Lambda([i], _apply_z3_lambda(lam, z3.Select(elems, i)))
    return mk(mapped_arr, list_len(s))


def list_mapi_expr(
    lam: z3.ExprRef, s: z3.ExprRef, result_elem_sort: z3.SortRef,
) -> z3.ExprRef:
    """Build ``seq_mapi(lam, s)`` as a fully-defined ListArr.

    Result: ``mk_list(Lambda([i], lam(i, elems[i])), len(s))``.
    """
    result_ls = list_sort(result_elem_sort)
    mk = result_ls.constructor(0)
    elems = list_elems(s)
    i = z3.FreshInt("mi")
    mapped_arr = z3.Lambda([i], _apply_z3_lambda(lam, i, z3.Select(elems, i)))
    return mk(mapped_arr, list_len(s))


# ---- Axiomatized UF: seq_fold_left / seq_fold_lefti -----------------------

_fold_rec_cache: dict[str, z3.FuncDeclRef] = {}


def list_fold_uf(
    lam: z3.ExprRef, init: z3.ExprRef, s: z3.ExprRef,
) -> tuple[z3.ExprRef, list[z3.BoolRef]]:
    """Build ``seq_fold_left(lam, init, s)`` with recursive axiom.

    Axiom (recursive specification over index)::

        fold_helper(lam, init, elems, 0)  == init
        fold_helper(lam, init, elems, n)  == lam(fold_helper(lam, init, elems, n-1), elems[n-1])
        result == fold_helper(lam, init, elems, len)
    """
    acc_sort = init.sort()
    elems = list_elems(s)
    length = list_len(s)
    elems_sort = elems.sort()

    cache_key = f"fold:{lam.sort()}:{acc_sort}:{elems_sort}"
    if cache_key not in _fold_rec_cache:
        fn = z3.RecFunction(
            f"fold_{_sanitize_sort_name(acc_sort)}_{_sanitize_sort_name(elems_sort)}",
            lam.sort(), acc_sort, elems_sort, z3.IntSort(), acc_sort,
        )
        l = z3.FreshConst(lam.sort(), "fl")
        a = z3.FreshConst(acc_sort, "fa")
        e = z3.FreshConst(elems_sort, "fe")
        n = z3.FreshInt("fn")
        z3.RecAddDefinition(fn, [l, a, e, n], z3.If(
            n <= 0,
            a,
            _apply_z3_lambda(l, fn(l, a, e, n - 1), z3.Select(e, n - 1)),
        ))
        _fold_rec_cache[cache_key] = fn

    fn = _fold_rec_cache[cache_key]
    result = fn(lam, init, elems, length)
    return result, []


def list_foldi_uf(
    lam: z3.ExprRef, init: z3.ExprRef, s: z3.ExprRef,
) -> tuple[z3.ExprRef, list[z3.BoolRef]]:
    """Build ``seq_fold_lefti(lam, init, s)`` with recursive axiom."""
    acc_sort = init.sort()
    elems = list_elems(s)
    length = list_len(s)
    elems_sort = elems.sort()

    cache_key = f"foldi:{lam.sort()}:{acc_sort}:{elems_sort}"
    if cache_key not in _fold_rec_cache:
        fn = z3.RecFunction(
            f"foldi_{_sanitize_sort_name(acc_sort)}_{_sanitize_sort_name(elems_sort)}",
            lam.sort(), acc_sort, elems_sort, z3.IntSort(), acc_sort,
        )
        l = z3.FreshConst(lam.sort(), "fl")
        a = z3.FreshConst(acc_sort, "fa")
        e = z3.FreshConst(elems_sort, "fe")
        n = z3.FreshInt("fn")
        z3.RecAddDefinition(fn, [l, a, e, n], z3.If(
            n <= 0,
            a,
            _apply_z3_lambda(l, n - 1, fn(l, a, e, n - 1), z3.Select(e, n - 1)),
        ))
        _fold_rec_cache[cache_key] = fn

    fn = _fold_rec_cache[cache_key]
    result = fn(lam, init, elems, length)
    return result, []


# ---- Axiomatized UF: seq_count --------------------------------------------

_count_rec_cache: dict[str, z3.FuncDeclRef] = {}


def list_count_uf(
    lam: z3.ExprRef, s: z3.ExprRef,
) -> tuple[z3.ExprRef, list[z3.BoolRef]]:
    """Build ``seq_count(lam, s)`` with recursive axiom.

    Axiom::

        count_helper(lam, elems, 0)  == 0
        count_helper(lam, elems, n)  == count_helper(lam, elems, n-1) + ite(lam(elems[n-1]), 1, 0)
        result == count_helper(lam, elems, len)
    """
    elems = list_elems(s)
    length = list_len(s)
    elems_sort = elems.sort()

    cache_key = f"count:{lam.sort()}:{elems_sort}"
    if cache_key not in _count_rec_cache:
        fn = z3.RecFunction(
            f"count_{_sanitize_sort_name(elems_sort)}",
            lam.sort(), elems_sort, z3.IntSort(), z3.IntSort(),
        )
        l = z3.FreshConst(lam.sort(), "cl")
        e = z3.FreshConst(elems_sort, "ce")
        n = z3.FreshInt("cn")
        z3.RecAddDefinition(fn, [l, e, n], z3.If(
            n <= 0,
            z3.IntVal(0),
            fn(l, e, n - 1) + z3.If(_apply_z3_lambda(l, z3.Select(e, n - 1)), 1, 0),
        ))
        _count_rec_cache[cache_key] = fn

    fn = _count_rec_cache[cache_key]
    result = fn(lam, elems, length)
    return result, []


# ---- Axiomatized UF: seq_indexof ------------------------------------------

def list_indexof_uf(
    s: z3.ExprRef, sub: z3.ExprRef, offset: z3.ExprRef,
) -> tuple[z3.ExprRef, list[z3.BoolRef]]:
    """Build ``seq_indexof(s, sub, offset)`` with first-occurrence axiom.

    Axiom (first-occurrence semantics)::

        (result == -1  AND  forall j in [offset, len): elems[j] != sub)
        OR
        (result >= offset  AND  result < len  AND  elems[result] == sub
         AND  forall j in [offset, result): elems[j] != sub)
    """
    fn = _get_list_uf("seq_indexof", s.sort(), sub.sort(), z3.IntSort(), z3.IntSort())
    result = fn(s, sub, offset)
    elems = list_elems(s)
    length = list_len(s)
    j = z3.FreshInt("ij")

    not_found = z3.And(
        result == -1,
        z3.ForAll([j], z3.Implies(
            z3.And(j >= offset, j < length),
            z3.Select(elems, j) != sub,
        )),
    )
    found = z3.And(
        result >= offset,
        result < length,
        z3.Select(elems, result) == sub,
        z3.ForAll([j], z3.Implies(
            z3.And(j >= offset, j < result),
            z3.Select(elems, j) != sub,
        )),
    )
    axioms = [z3.Or(not_found, found)]
    return result, axioms


# ---------------------------------------------------------------------------
# AST evaluator — concrete evaluation of list UF applications
# ---------------------------------------------------------------------------

def _eval_list_arr(expr: z3.ExprRef, ctx: dict[str, type]) -> list:
    """Evaluate a ListArr expression to a Python list."""
    val = eval_z3(expr, ctx)
    if isinstance(val, list):
        return val
    raise TypeError(f"Expected list, got {type(val)} from {expr}")


def _apply_z3_lambda(lam: z3.ExprRef, *args: z3.ExprRef) -> z3.ExprRef:
    """Apply a Z3 Lambda (which is an Array) to arguments via Select.

    A multi-binder Lambda([x, y], body) creates a multi-index Array,
    so we pass all indices to a single Select call.
    """
    return z3.Select(lam, *args)


def eval_z3(expr: z3.ExprRef, nominal_pyty_ctx: dict[str, type]) -> Any:
    """Evaluate a Z3 expression to a Python value.

    Extends ``from_z3`` with concrete evaluation of list UF applications
    (seq_fold_left, seq_count, seq_indexof) by walking the Z3 AST and
    computing in Python.  Fully-defined operations (seq_map, seq_mapi)
    are handled natively by ``from_z3`` since they are expressed as
    Array Lambdas.

    This function should be used instead of ``from_z3`` at runtime
    evaluation sites (e.g., ``_apply_update``, ``eval_expr``) where
    update expressions may contain list HOFs.
    """
    expr = z3.simplify(expr)

    # Delegate to from_z3 for standard values; catch UF applications here
    if not z3.is_app(expr):
        return from_z3(expr, nominal_pyty_ctx)

    decl = expr.decl()
    name = decl.name()

    # --- RecFunction applications (fold, count) ---
    # RecFunction names are generated by our cache; match by prefix.

    if name.startswith("fold_") or name == "seq_fold_left":
        # fold_<sort>(lam, init, elems_arr, n)
        # Evaluate: iterate lam over elems[0..n-1] starting from init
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
    available = list(_BUILTIN_TYPES_MAP.keys())
    if custom_sorts:
        available += [k for k in custom_sorts if k not in _BUILTIN_TYPES_MAP]
    raise ValueError(
        f"Unknown type: {type_str!r}.\n"
        f"Fix: use one of the available types: {available}. "
        f"Check spelling (types are case-sensitive for custom data models)."
    )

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

    def get_description(self, tool_name: str) -> str:
        tool_def = self.defs.get(tool_name)
        if tool_def is None:
            raise ValueError(f"Tool '{tool_name}' is not registered")
        return tool_def.description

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


# ---------------------------------------------------------------------------
# Plan registry  (hierarchical plans)
# ---------------------------------------------------------------------------

class PlanRegistry:
    """Registry of named, verified sub-plans for hierarchical composition.

    Each registered sub-plan has a derived :class:`ActionContract` that
    summarises its input-output behaviour.  Parent plans reference
    sub-plans by name; the compiler uses the derived contract exactly
    as if it were a tool contract.
    """

    def __init__(self) -> None:
        self._plans: dict[str, 'Plan'] = {}
        self._contracts: dict[str, ActionContract] = {}
        self._result_sorts: dict[str, z3.SortRef] = {}
        self._docstrings: dict[str, str] = {}
        self._pre_defined = set()

    # -- registration -------------------------------------------------------

    def register(self, name: str, plan: 'Plan', docstring: str = "", pre_defined: bool = False) -> ActionContract:
        """Register a verified sub-plan and derive its contract.

        The *plan* **must** have ``output_vars`` populated (from the
        ``outputs`` block in the DSL).  Raises :class:`ValueError` on
        cycles or missing outputs.
        """
        if name in self._plans:
            raise ValueError(f"Sub-plan '{name}' is already registered")
        if not plan.output_vars:
            raise ValueError(
                f"Sub-plan '{name}' has no declared outputs. "
                f"Add an 'outputs {{ ... }}' block to the plan."
            )
        # Cycle detection: sub-plan must not reference *this* plan
        if plan.plan_registry is not None:
            for t in plan.transitions:
                if t.is_sub_plan and t.sub_plan_name == name:
                    raise ValueError(
                        f"Cycle detected: sub-plan '{name}' references itself"
                    )
        plan.analyze()
        contract, result_sort = derive_plan_contract(plan, name)
        self._plans[name] = plan
        self._contracts[name] = contract
        self._result_sorts[name] = result_sort
        self._docstrings[name] = docstring
        if pre_defined:
            self._pre_defined.add(name)
        return contract

    def plans(self) -> list[str]:
        """Return a list of registered plan names."""
        return list(self._plans.keys())

    def get_plan(self, name: str) -> 'Plan':
        return self._plans[name]

    def get_contract(self, name: str) -> ActionContract:
        return self._contracts[name]

    def get_result_sort(self, name: str) -> z3.SortRef:
        return self._result_sorts[name]
    
    def get_docstring(self, name: str) -> str:
        return self._docstrings[name]

    def has(self, name: str) -> bool:
        return name in self._plans

    def has_halting(self, name: str) -> bool:
        return len(self._plans[name].halting) > 0
    
    def set_docstring(self, name: str, docstring: str) -> None:
        if name not in self._plans:
            raise ValueError(f"Plan '{name}' is not registered")
        self._docstrings[name] = docstring
    
    def reset(self) -> None:
        dels = set(self._plans.keys()) - self._pre_defined
        for k in dels:
            del self._plans[k]
            del self._contracts[k]
            del self._result_sorts[k]
            del self._docstrings[k]

def derive_plan_contract(
    plan: 'Plan',
    plan_name: str,
) -> tuple[ActionContract, z3.SortRef]:
    """Derive an :class:`ActionContract` from a verified sub-plan.

    Uses ``plan.output_vars`` (from the ``outputs`` block) to determine
    outputs.  When the sub-plan has halting states the result sort is a
    tagged union ``Accepted(outputs…) | Halted``; otherwise a plain sort
    (single output) or tuple datatype (multiple outputs).

    Returns ``(contract, result_sort)``.
    """
    # --- params: one z3 constant per input variable ---------------------------
    params: list[z3.ExprRef] = []
    input_names: list[str] = list(plan.input_names) if plan.input_names else list(plan.concrete_initial_ctx.keys())
    for vname in input_names:
        sort = plan.typing_ctx[plan.initial_label][vname]
        params.append(z3.Const(f"_p_{vname}", sort))

    # --- result sort ----------------------------------------------------------
    has_halting = len(plan.halting) > 0
    output_vars = plan.output_vars  # dict[str, z3.SortRef]

    if has_halting:
        result_dt = z3.Datatype(f"PResult_{plan_name}")
        result_dt.declare("accepted", *[(v, s) for v, s in output_vars.items()])
        result_dt.declare("halted")
        result_sort = result_dt.create()
    elif len(output_vars) == 1:
        result_sort = next(iter(output_vars.values()))
    else:
        result_dt = z3.Datatype(f"PResult_{plan_name}")
        result_dt.declare("result", *[(v, s) for v, s in output_vars.items()])
        result_sort = result_dt.create()

    result = z3.Const("$__result__", result_sort)

    # --- precondition: conjunction of input constraints -----------------------
    # Build substitution pairs: internal_var -> param for ALL input vars at once.
    subst_pairs = []
    for i, vname in enumerate(input_names):
        subst_pairs.append((z3.Const(vname, params[i].sort()), params[i]))

    pre_parts: list[z3.BoolRef] = []
    for i, vname in enumerate(input_names):
        if vname in plan.input_constraints:
            renamed = z3.substitute(plan.input_constraints[vname], *subst_pairs)
            pre_parts.append(renamed)
    # Deduplicate (multi-variable requires appear under each variable key)
    seen = set()
    unique_pre: list[z3.BoolRef] = []
    for p in pre_parts:
        key = p.sexpr()
        if key not in seen:
            seen.add(key)
            unique_pre.append(p)
    pre = z3.And(*unique_pre) if unique_pre else z3.BoolVal(True)

    # --- postcondition ---------------------------------------------------------
    # When ensures clauses are provided, use them directly as the accepted-
    # branch postcondition.  Otherwise use True (no guarantees) since the
    # derived value summaries reference intermediate variables that are not
    # available in parent plans.
    post_parts: list[z3.BoolRef] = []

    if plan.ensures:
        ens_preds: list[z3.BoolRef] = []
        for ens_expr in plan.ensures:
            ens = ens_expr
            # Substitute output variables with $__result__ accessors
            for idx, (ovar, osort) in enumerate(output_vars.items()):
                internal_v = z3.Const(ovar, osort)
                if has_halting:
                    replacement = result_sort.accessor(0, idx)(result)
                elif len(output_vars) == 1:
                    replacement = result
                else:
                    replacement = result_sort.accessor(0, idx)(result)
                ens = z3.substitute(ens, (internal_v, replacement))
            # Substitute input variables with params
            for j, iname in enumerate(input_names):
                iv = z3.Const(iname, params[j].sort())
                ens = z3.substitute(ens, (iv, params[j]))
            ens_preds.append(ens)

        if has_halting:
            recognizer = result_sort.recognizer(0)  # is_accepted
            post_parts.append(z3.And(recognizer(result), *ens_preds))
        else:
            post_parts.append(z3.And(*ens_preds))
    else:
        # No ensures: postcondition is True (no guarantees beyond acceptance)
        if has_halting:
            recognizer = result_sort.recognizer(0)  # is_accepted
            post_parts.append(recognizer(result))
        else:
            post_parts.append(z3.BoolVal(True))

    if has_halting:
        halted_recognizer = result_sort.recognizer(1)  # is_halted
        post_parts.append(halted_recognizer(result))

    if not post_parts:
        post = z3.BoolVal(True)
    elif len(post_parts) == 1:
        post = post_parts[0]
    else:
        post = z3.Or(*post_parts)

    contract = ActionContract(
        params=tuple(params),
        result=result,
        pre=z3.simplify(pre),
        post=z3.simplify(post),
    )
    return contract, result_sort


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


def solve_for_value(expr: z3.ExprRef) -> z3.ExprRef:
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
        keys_arr_sort = z3.ArraySort(ks, z3.BoolSort())
        vals_arr = z3.FreshConst(vals_arr_sort, prefix="dv")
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
        elems_arr = z3.FreshConst(elems_arr_sort, prefix="le")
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
    
def _is_dt_constructor(expr: z3.ExprRef) -> bool:
    """True when *expr* is a datatype constructor application."""
    return z3.is_app(expr) and expr.decl().kind() == z3.Z3_OP_DT_CONSTRUCTOR


def _extract_seq_elements(expr: z3.ExprRef) -> list[z3.ExprRef] | None:
    """Walk Concat/Unit/Empty AST to extract elements directly.

    Returns ``None`` if the expression is not in a recognised form.
    """
    result: list[z3.ExprRef] = []
    worklist = [expr]
    while worklist:
        e = worklist.pop()
        if not z3.is_app(e):
            return None
        kind = e.decl().kind()
        if kind == z3.Z3_OP_SEQ_EMPTY:
            continue
        elif kind == z3.Z3_OP_SEQ_UNIT:
            result.append(e.arg(0))
        elif kind == z3.Z3_OP_SEQ_CONCAT:
            # Push right-to-left so left is processed first
            for j in range(e.num_args() - 1, -1, -1):
                worklist.append(e.arg(j))
        else:
            return None  # unrecognised form
    return result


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
    for j in range(ctor.arity()):
        field_name = sort.accessor(ctor_idx, j).name()
        child = expr.arg(j) if use_ast else sort.accessor(ctor_idx, j)(expr)
        field_values[field_name] = from_z3(child, nominal_pyty_ctx)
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
            length = solve_for_value(length_expr).as_long()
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
    solved = solve_for_value(expr)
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
    return eval_z3(z3.simplify(z3.substitute(z3_expr, *subs)), nominal_py_ctx)


def compile_plan(
    plan_def: PlanDef,
    tool_registry: ToolRegistry,
    plan_registry: PlanRegistry | None = None,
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
            if vtype not in py_custom_sorts:
                raise ValueError(
                    f"Unknown type '{vtype}' for variable '{vname}'.\n"
                    f"Fix: use one of the available types: {', '.join(py_custom_sorts.keys())}. "
                    f"Check spelling (types are case-sensitive for custom data models)."
                )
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
    invoke_groups: dict[tuple[str, str], list[TransitionDef]] = {}

    for tdef in plan_def.transitions:
        if tdef.sub_plan_call is not None:
            key = (tdef.src, tdef.sub_plan_call.plan_name)
            invoke_groups.setdefault(key, []).append(tdef)
        else:
            expanded_tdefs.append(tdef)

    for (src, pname), branches in invoke_groups.items():
        if pname not in plan_def.uses:
            raise ValueError(f"Sub-plan '{pname}' used in transitions from state '{src}' is not listed in the plan's 'uses' section."
                             f"Fix: if {pname} is given, add '{pname}' to the 'uses' list at the top of the plan definition. Otherwise define {pname} first.")
        action_name = f"__invoke__{pname}"
        if len(branches) == 1 and branches[0].invoke_outcome == "accepted" and (
            plan_registry is None or not plan_registry.has_halting(pname)
        ):
            # Single-outcome (no halting): use the branch directly, no intermediate state
            expanded_tdefs.append(branches[0])
        else:
            # Multi-outcome: introduce intermediate state
            intermediate = f"__invoke_{pname}_at_{src}"
            if intermediate not in plan_def.states:
                plan_def.states.append(intermediate)

            # Use a variable unique to this invocation site to carry the
            # invoke result (since $__result__ is transition-local).
            invoke_result_var = f"__invoke_result_{pname}_at_{src}"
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
                dt_name = f"LLMEval_{tdef.src}"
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
        else:
            tdef_action = tdef.action

        if tdef_action not in contracts:
            from anchor.utils.exceptions import UnrecoverableError
            logger.error(f"Transition {tdef.src} --[{tdef_action}]--> {tdef.dst} has no registered contract; available contracts: {', '.join(contracts.keys())}")
            raise UnrecoverableError(
                f"Transition action {tdef_action!r} has no registered tool contract; cannot compile transition.\n"
                f"Fix: use one of the available tools: {', '.join(contracts.keys())}. Check spelling of the tool name."
            )

        is_sub_plan = tdef.sub_plan_call is not None
        sub_plan_name = tdef.sub_plan_call.plan_name if tdef.sub_plan_call else None

        # Guard and update start as strings; will be parsed iteratively.
        transitions.append(Transition(
            src=tdef.src,
            dst=tdef.dst,
            action=tdef_action,
            args=tuple(args), # compiled to Z3 below
            return_type=contracts[tdef_action].result.sort(),
            contract=contracts[tdef_action],
            raw_args=tuple(args),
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
        from anchor.verify.language.core import _free_vars
        input_sort_ctx = {vname: var_sorts[vname] for vname in plan_def.input_names if vname in var_sorts}
        for req_str in plan_def.requires:
            req_expr = _parse(req_str, input_sort_ctx, custom_sorts)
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
                now_parsing = None
                try:
                    if raw_guards[idx] is not None and raw_guards[idx] != "otherwise" and isinstance(t.guard, z3.BoolRef) and z3.is_true(t.guard):
                        try:
                            now_parsing = t.guard
                            t.guard = _parse(str(raw_guards[idx]), ctx, custom_sorts)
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
                                now_parsing = str(expr_str)
                                t.update[var_name] = _parse(str(expr_str), ctx | {'$__result__': contract.result.sort()}, custom_sorts)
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
                        from anchor.plan.transition import LLMEvalSpec as _LLMEvalSpec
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
                    raise SyntaxError(
                        f"Error in transition {t.src} -> {t.dst} (action={t.action!r}) when parsing {now_parsing}: {exc}"
                    ) from exc
                except z3.Z3Exception as exc:
                    raise SyntaxError(
                        f"Type error in transition {t.src} -> {t.dst} (action={t.action!r}) when parsing {now_parsing}: {exc}"
                    ) from exc

                queue.append(t.dst)

    # ------------------------------------------------------------------
    # 7b. Resolve ``otherwise`` guards
    # ------------------------------------------------------------------
    # ``otherwise`` is syntactic sugar for NOT(g1 OR g2 OR ...) where
    # g1..gN are the other guards leaving the same source state.
    for idx, t in enumerate(plan.transitions):
        if raw_guards[idx] == "otherwise":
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
            raise ValueError(
                f"Unparsed guard on {t.src}->{t.dst}: {raw_guards[idx]!r}.\n"
                f"Variables available at state '{t.src}': {avail_at_src}\n"
                f"Fix: the guard references a variable that is not available at state '{t.src}'. "
                f"Declare it in the inputs block or assign it via an update expression in a state "
                f"that precedes '{t.src}'."
            )
        if raw_updates[idx]:
            raise ValueError(
                f"Unparsed updates on {t.src}->{t.dst}: {raw_updates[idx]}.\n"
                f"Variables available at state '{t.src}': {avail_at_src}\n"
                f"Fix: the update expression references a variable that is not available at state '{t.src}'. "
                f"Ensure all variables used in the RHS are declared in inputs or assigned in a state "
                f"that precedes '{t.src}'."
            )
        if idx not in args_processed_transitions and t.llm_eval_spec is None:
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
                f"Fix: ensure all infer(...) arguments are declared or assigned before state '{t.src}'."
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
        for ens_str in plan_def.ensures:
            ens_expr = _parse(ens_str, ensures_sort_ctx, custom_sorts)
            plan.ensures.append(ens_expr)

    plan.axioms = _plan_axioms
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

    if "(" not in text:
        raise ValueError(
            f"Expected 'tool_name(args)' in call statement, but no '(' found in: {text!r}"
        )
    paren_open = text.index("(")
    tool_name = text[:paren_open].strip()
    if ")" not in text:
        raise ValueError(
            f"Expected closing ')' in call statement: {text!r}"
        )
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


def _parse_invoke_line(line: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse ``plan_name(arg1, arg2)`` from an invoke statement.

    Returns ``(plan_name, args_list)`` in the same format as
    :func:`_parse_call_line`.
    """
    return _parse_call_line(line)


def _parse_invoke_block(
    src: str,
    invoke_header: str,
    outcome_body: str,
) -> list[TransitionDef]:
    """Parse an invoke statement with ``accepted``/``halted`` outcome branches.

    *invoke_header* is the ``plan_name(args)`` part (after the ``invoke``
    keyword, before the ``{`` of the outcome block).

    Returns one :class:`TransitionDef` per outcome branch.
    """
    plan_name, args = _parse_invoke_line(invoke_header)
    action_name = f"__invoke__{plan_name}"
    sub_plan_call = SubPlanCallDef(plan_name=plan_name, args=args)

    transitions: list[TransitionDef] = []
    text = outcome_body
    pos = 0

    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break

        # Match ``accepted(out1, out2) => { ... }`` or ``halted => { ... }``
        m_accepted = _re.match(r"accepted\s*\(([^)]*)\)\s*=>", text[pos:])
        m_halted = _re.match(r"halted\s*=>", text[pos:])

        if m_accepted:
            outcome = "accepted"
            bindings_str = m_accepted.group(1).strip()
            output_bindings = [b.strip() for b in bindings_str.split(",") if b.strip()] if bindings_str else []
            pos += m_accepted.end()
        elif m_halted:
            outcome = "halted"
            output_bindings = []
            pos += m_halted.end()
        else:
            pos += 1
            continue

        # Skip whitespace to find '{'
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] != "{":
            raise ValueError(
                f"Expected '{{' after '{outcome} =>' in invoke block at state '{src}'"
            )
        close = _find_matching_brace(text, pos)
        branch_body = text[pos + 1 : close]
        pos = close + 1

        # Parse branch body for updates and goto
        update: dict[str, str] = {}
        dst: str | None = None
        for raw_line in branch_body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("goto "):
                dst = line[5:].strip()
            elif line.startswith("call "):
                raise ValueError(
                    f"'call' statements are not allowed inside invoke "
                    f"'{outcome}' branches at state '{src}'. "
                    f"Only variable updates and 'goto' are permitted. "
                    f"Move the tool call to a separate state that the "
                    f"'{outcome}' branch transitions to via 'goto'."
                )
            elif line.startswith("invoke "):
                raise ValueError(
                    f"'invoke' statements are not allowed inside invoke "
                    f"'{outcome}' branches at state '{src}'. "
                    f"Only variable updates and 'goto' are permitted. "
                    f"Move the invoke to a separate state that the "
                    f"'{outcome}' branch transitions to via 'goto'."
                )
            else:
                m = _re.match(r"^([A-Za-z_]\w*)\s*=(?!=)\s*(.+)$", line)
                if m:
                    update[m.group(1)] = m.group(2).strip()

        if dst is None:
            raise ValueError(
                f"'{outcome}' branch in invoke at state '{src}' is missing a 'goto' statement."
            )

        transitions.append(TransitionDef(
            src=src,
            dst=dst,
            action=action_name,
            args=args,
            guard=None,
            update=update,
            sub_plan_call=sub_plan_call,
            invoke_outcome=outcome,
            invoke_output_bindings=output_bindings if outcome == "accepted" else None,
        ))

    if not transitions:
        raise ValueError(
            f"invoke block at state '{src}' has no outcome branches. "
            f"Add 'accepted(...) => {{ ... }}' and/or 'halted => {{ ... }}'."
        )

    return transitions


def _parse_llm_eval_block(src: str, guard: str | None, body: str) -> TransitionDef:
    """Parse an llm_eval construct from a transition arm body.

    Syntax::

        llm_eval var: Type = infer(arg1, arg2, ...)
            [hint 'instruction text']
            ensures { φ }
            [retries N]
            [model 'model-name']
        goto next_state

    Multi-output::

        llm_eval (var1: Type1, var2: Type2) = infer(arg1, ...)
            ensures { φ }
        goto next_state
    """
    from anchor.mcp.schemas import LLMEvalDef, LLMEvalOutputDef

    text = body.strip()

    # --- Extract the llm_eval header (everything before 'ensures') ----------
    # Find 'ensures' keyword at line start or after whitespace
    ensures_match = _re.search(r'\bensures\s*\{', text)
    if ensures_match is None:
        raise ValueError(
            f"llm_eval in state '{src}' is missing an 'ensures {{ ... }}' block.\n"
            f"Fix: every llm_eval must have an ensures clause specifying the postcondition."
        )

    header_text = text[:ensures_match.start()].strip()

    # Remove the 'llm_eval' prefix
    if header_text.startswith("llm_eval"):
        header_text = header_text[len("llm_eval"):].strip()

    # --- Parse outputs and infer args from header ---------------------------
    # Header is either:
    #   var: Type = infer(arg1, arg2, ...)
    #   (var1: Type1, var2: Type2) = infer(arg1, arg2, ...)
    eq_match = _re.search(r'\s*=\s*infer\s*\(', header_text)
    if eq_match is None:
        raise ValueError(
            f"llm_eval in state '{src}': expected '= infer(...)' after output declarations.\n"
            f"Got: {header_text!r}\n"
            f"Fix: use 'llm_eval var: Type = infer(arg1, arg2, ...)'."
        )

    outputs_text = header_text[:eq_match.start()].strip()
    # Find the closing ')' for infer(...)
    infer_paren_start = eq_match.end() - 1  # position of '(' in 'infer('
    # Count from the original text to find matching paren
    infer_abs_start = header_text.index("infer(") + len("infer(") - 1
    paren_depth = 1
    i = infer_abs_start + 1
    while i < len(header_text) and paren_depth > 0:
        if header_text[i] == '(':
            paren_depth += 1
        elif header_text[i] == ')':
            paren_depth -= 1
        i += 1
    args_text = header_text[infer_abs_start + 1 : i - 1].strip()

    # Parse output declarations
    outputs: list[LLMEvalOutputDef] = []
    if outputs_text.startswith("(") and outputs_text.endswith(")"):
        # Multi-output: (var1: Type1, var2: Type2)
        inner = outputs_text[1:-1].strip()
        for part in inner.split(","):
            part = part.strip()
            if ":" not in part:
                raise ValueError(
                    f"llm_eval output '{part}' must have a type annotation (e.g., 'var: Type')."
                )
            colon = part.index(":")
            oname = part[:colon].strip()
            otype = part[colon + 1:].strip()
            outputs.append(LLMEvalOutputDef(name=oname, type=otype))
    else:
        # Single output: var: Type
        if ":" not in outputs_text:
            raise ValueError(
                f"llm_eval output '{outputs_text}' must have a type annotation (e.g., 'var: Type')."
            )
        colon = outputs_text.index(":")
        oname = outputs_text[:colon].strip()
        otype = outputs_text[colon + 1:].strip()
        outputs.append(LLMEvalOutputDef(name=oname, type=otype))

    # Parse infer arguments
    arg_names: list[str] = []
    if args_text:
        for a in args_text.split(","):
            a = a.strip()
            if a:
                arg_names.append(a)

    # --- Parse ensures block ------------------------------------------------
    ensures_brace = text.index("{", ensures_match.start())
    ensures_close = _find_matching_brace(text, ensures_brace)
    ensures_str = text[ensures_brace + 1 : ensures_close].strip()

    # --- Parse optional trailing clauses (hint, retries, model, goto) -------
    rest = text[ensures_close + 1:]
    hint: str | None = None
    retries: int = 3
    model: str | None = None
    dst: str | None = None

    extra_updates: dict[str, str] = {}
    for raw_line in rest.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("hint "):
            # hint 'text' or hint "text"
            hint_val = line[5:].strip()
            if (hint_val.startswith("'") and hint_val.endswith("'")) or \
               (hint_val.startswith('"') and hint_val.endswith('"')):
                hint_val = hint_val[1:-1]
            hint = hint_val
        elif line.startswith("retries "):
            retries = int(line[8:].strip())
        elif line.startswith("model "):
            model_val = line[6:].strip()
            if (model_val.startswith("'") and model_val.endswith("'")) or \
               (model_val.startswith('"') and model_val.endswith('"')):
                model_val = model_val[1:-1]
            model = model_val
        elif line.startswith("goto "):
            dst = line[5:].strip()
        elif "=" in line and not line.startswith("="):
            # Variable update: var = expr
            eq_idx = line.index("=")
            lhs = line[:eq_idx].strip()
            rhs = line[eq_idx + 1:].strip()
            if lhs and rhs and lhs.isidentifier():
                extra_updates[lhs] = rhs

    # Check for hint BEFORE ensures (between header and ensures)
    pre_ensures = text[eq_match.end():ensures_match.start()].strip()
    # After the infer(...) closing paren and before ensures
    after_infer = text[text.index(")", eq_match.end()) + 1 : ensures_match.start()].strip()
    for raw_line in after_infer.splitlines():
        line = raw_line.strip()
        if line.startswith("hint "):
            hint_val = line[5:].strip()
            if (hint_val.startswith("'") and hint_val.endswith("'")) or \
               (hint_val.startswith('"') and hint_val.endswith('"')):
                hint_val = hint_val[1:-1]
            hint = hint_val

    if dst is None:
        raise ValueError(
            f"llm_eval in state '{src}' is missing a 'goto' statement.\n"
            f"Fix: every llm_eval block must end with 'goto <state_label>'."
        )

    llm_eval_def = LLMEvalDef(
        outputs=outputs,
        args=arg_names,
        ensures=ensures_str,
        hint=hint,
        retries=retries,
        model=model,
    )

    # Build update: each output variable gets stored from $__result__,
    # then merge any extra updates from the body (e.g., payment_id = chosen).
    update: dict[str, str] = {}
    output_names = {o.name for o in outputs}
    if len(outputs) == 1:
        update[outputs[0].name] = "$__result__"
    else:
        for out in outputs:
            update[out.name] = f"$__result__._f_{out.name}"
    # Build substitution map: output name → $__result__ expression
    _out_subst: dict[str, str] = {}
    if len(outputs) == 1:
        _out_subst[outputs[0].name] = "$__result__"
    else:
        for out in outputs:
            _out_subst[out.name] = f"$__result__._f_{out.name}"
    # Rewrite extra update RHS: replace references to llm_eval output names
    # with the corresponding $__result__ expression, since the output var
    # is only materialized as $__result__ at compilation time.
    for lhs, rhs in extra_updates.items():
        rewritten = rhs
        for oname, replacement in _out_subst.items():
            # Replace whole-word occurrences of the output name
            import re as _re_mod
            rewritten = _re_mod.sub(
                rf'\b{_re_mod.escape(oname)}\b', replacement, rewritten
            )
        update[lhs] = rewritten

    return TransitionDef(
        src=src,
        dst=dst,
        action="$llm_eval",
        args=[{"var": a} for a in arg_names],
        guard=guard if guard else None,
        update=update,
        llm_eval_def=llm_eval_def,
    )


def _parse_transition_body(
    src: str,
    guard: str | None,
    body: str,
) -> TransitionDef | list[TransitionDef]:
    """Extract :class:`TransitionDef`(s) from one arm's body text.

    Returns a single ``TransitionDef`` for ``call``/``goto`` arms, or a
    list for ``invoke`` arms with outcome branches.
    """
    # --- Check for invoke-with-outcome-block syntax in the full body --------
    # This handles cases like ``{ invoke plan(args) { accepted => {...} } }``
    # where the invoke is wrapped inside a transition arm.
    text = body
    scan = 0
    while scan < len(text) and text[scan].isspace():
        scan += 1
    invoke_match = _re.match(r"invoke\s+", text[scan:])
    if invoke_match:
        invoke_start = scan + invoke_match.end()
        # Find the closing ')' of the argument list.
        paren_depth = 0
        found_paren = False
        header_end = invoke_start
        for i in range(invoke_start, len(text)):
            if text[i] == '(':
                paren_depth += 1
                found_paren = True
            elif text[i] == ')':
                paren_depth -= 1
                if paren_depth == 0 and found_paren:
                    header_end = i + 1
                    break
        invoke_header = text[invoke_start:header_end].strip()
        # Skip whitespace after header to check for outcome block '{'.
        peek = header_end
        while peek < len(text) and text[peek].isspace():
            peek += 1
        if peek < len(text) and text[peek] == "{":
            # Full form: invoke with outcome branches.
            close = _find_matching_brace(text, peek)
            outcome_body = text[peek + 1 : close]
            transitions = _parse_invoke_block(src, invoke_header, outcome_body)
            # Apply the outer guard (from the enclosing arm) to all branches.
            if guard:
                for t in transitions:
                    t.guard = guard
            return transitions
        # Otherwise fall through to line-by-line processing (shorthand invoke).

    # --- Check for llm_eval construct -----------------------------------------
    llm_eval_match = _re.match(r"llm_eval\s+", text[scan:])
    if llm_eval_match:
        return _parse_llm_eval_block(src, guard, body)

    # --- Line-by-line processing for simple transitions ---------------------
    action: str | None = None
    args: list[dict[str, Any]] = []
    update: dict[str, str] = {}
    dst: str | None = None
    # Sub-plan shorthand: ``invoke plan(args)`` without outcome block
    sub_plan_call: SubPlanCallDef | None = None

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("call "):
            action, args = _parse_call_line(line[5:])
        elif line.startswith("invoke "):
            # Shorthand form: ``invoke plan(args)`` (no outcome block)
            plan_name, invoke_args = _parse_invoke_line(line[7:])
            action = f"__invoke__{plan_name}"
            args = invoke_args
            sub_plan_call = SubPlanCallDef(plan_name=plan_name, args=invoke_args)
        elif line.startswith("goto "):
            dst = line[5:].strip()
        else:
            # Update assignment: ``var = expr``
            # Match first '=' that is not part of '==', '>=', '<=', '!='
            m = _re.match(r"^([A-Za-z_]\w*)\s*=(?!=)\s*(.+)$", line)
            if m:
                update[m.group(1)] = m.group(2).strip()

    if dst is None:
        body_preview = body.strip()[:80]
        raise ValueError(
            f"Transition arm in state '{src}' is missing a 'goto' statement.\n"
            f"Arm body: {body_preview!r}\n"
            f"Fix: every transition body must end with 'goto <state_label>'. "
            f"Add a goto to specify the next state. "
            f"Example: 'goto next_state' on its own line after 'call tool(...)' and any updates."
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
        sub_plan_call=sub_plan_call,
        invoke_outcome="accepted" if sub_plan_call is not None else None,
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

        # Check for ``invoke plan_name(args) { ... }`` (with outcome block)
        invoke_match = _re.match(r"invoke\s+", text[pos:])
        if invoke_match:
            invoke_start = pos + invoke_match.end()
            # Find the opening '{' of the outcome block.
            # The invoke header is everything between 'invoke ' and the '{'.
            brace_search = invoke_start
            # We need to skip the plan_name(args) part first.
            # Find the ')' that closes the argument list, then look for '{'
            paren_depth = 0
            found_paren = False
            header_end = invoke_start
            for i in range(invoke_start, len(text)):
                if text[i] == '(':
                    paren_depth += 1
                    found_paren = True
                elif text[i] == ')':
                    paren_depth -= 1
                    if paren_depth == 0 and found_paren:
                        header_end = i + 1
                        break

            invoke_header = text[invoke_start:header_end].strip()

            # Skip whitespace after the header to check for outcome block '{'
            peek = header_end
            while peek < len(text) and text[peek].isspace():
                peek += 1

            if peek < len(text) and text[peek] == "{":
                # Full form: invoke with outcome branches
                close = _find_matching_brace(text, peek)
                outcome_body = text[peek + 1 : close]
                pos = close + 1
                transitions.extend(
                    _parse_invoke_block(state_name, invoke_header, outcome_body)
                )
                continue
            # Otherwise fall through — could be shorthand inside a { } arm

        if text[pos] == "{":
            # Unconditional arm
            close = _find_matching_brace(text, pos)
            arm_body = text[pos + 1 : close]
            pos = close + 1
            result = _parse_transition_body(state_name, None, arm_body)
            if isinstance(result, list):
                transitions.extend(result)
            else:
                transitions.append(result)
        else:
            # Guarded arm: ``guard_expr => { ... }``
            # Find the `` => `` delimiter (distinct from ``>=`` or ``<=``)
            arrow = text.find("=>", pos)
            if arrow == -1:
                # No guard arrow found — treat the remaining body as a single
                # unconditional transition (the LLM likely omitted the inner
                # braces that the DSL requires for unconditional arms).
                remaining = text[pos:].strip()
                if remaining:
                    result = _parse_transition_body(state_name, None, remaining)
                    if isinstance(result, list):
                        transitions.extend(result)
                    else:
                        transitions.append(result)
                break
            # Ensure this is really the arm arrow, not part of '>=' read backwards.
            # '=>' is '=' then '>'; '>=' is '>' then '='. So just check char before.
            guard_expr = text[pos:arrow].strip()
            pos = arrow + 2
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text) or text[pos] != "{":
                snippet = text[pos:pos+30].split("\n")[0] if pos < len(text) else "(end of block)"
                raise ValueError(
                    f"Expected '{{' after '=>' in state '{state_name}', got: {snippet!r}.\n"
                    f"Guard expression: {guard_expr!r}\n"
                    f"Fix: each guarded arm must be 'guard_expr => {{ ... }}'. "
                    f"Ensure the opening brace '{{' follows the '=>' arrow."
                )
            close = _find_matching_brace(text, pos)
            arm_body = text[pos + 1 : close]
            pos = close + 1
            result = _parse_transition_body(state_name, guard_expr, arm_body)
            if isinstance(result, list):
                transitions.extend(result)
            else:
                transitions.append(result)

    return transitions


def parse_plans(text: str) -> dict[str, PlanDef]:
    """Parse a multi-plan definition string into named :class:`PlanDef` objects.

    The input text contains one or more ``plan <name> { ... }`` blocks.
    Each block's body uses the same syntax as a single-plan string
    (inputs, outputs, vars, state blocks, accepting/halting declarations).

    Returns a dict mapping plan names to their :class:`PlanDef`.
    Raises :class:`ValueError` on duplicate plan names.
    """
    stripped = _strip_comments(text)
    plans: dict[str, PlanDef] = {}
    pos = 0
    while pos < len(stripped):
        while pos < len(stripped) and stripped[pos].isspace():
            pos += 1
        if pos >= len(stripped):
            break
        m = _re.match(r"plan\s+([A-Za-z_]\w*)\s*\{", stripped[pos:])
        if not m:
            line_no = stripped[:pos].count("\n") + 1
            snippet = stripped[pos:pos+60].split("\n")[0]
            raise ValueError(
                f"Expected 'plan <name> {{' at line {line_no}, got: {snippet!r}.\n"
                f"Fix: every plan must start with 'plan <name> {{'. Check for typos, "
                f"missing 'plan' keyword, or unbalanced braces from a previous block."
            )
        name = m.group(1)
        if name in plans:
            raise ValueError(f"Duplicate plan name: '{name}'")
        brace_pos = pos + m.end() - 1  # position of the '{'
        try:
            close = _find_matching_brace(stripped, brace_pos)
        except ValueError:
            line_no = stripped[:brace_pos].count("\n") + 1
            raise ValueError(
                f"Unmatched '{{' for plan '{name}' starting at line {line_no}.\n"
                f"Fix: ensure every '{{' has a matching '}}'. Check for unclosed "
                f"state blocks or string literals inside the plan body."
            )
        body = stripped[brace_pos + 1 : close]
        pos = close + 1
        try:
            plans[name] = parse_plan(name, body)
        except (ValueError, KeyError, TypeError) as exc:
            raise type(exc)(
                f"Error in plan '{name}': {exc}"
            ) from exc
    return plans


def compile_plans(
    plan_defs: dict[str, PlanDef],
    tool_registry: ToolRegistry,
    plan_registry: PlanRegistry,
    is_built_in: bool = False,
) -> dict[str, 'Plan']:
    """Compile multiple named plans with dependency resolution.

    Plans are compiled in topological order of their ``uses`` dependencies.
    Each compiled plan is registered in a shared :class:`PlanRegistry` so
    that later plans can invoke earlier ones.  Recursive dependencies
    (cycles) are rejected.

    Returns ``plans_dict`` where *plans_dict* maps
    plan names to compiled :class:`Plan` objects.
    """
    # --- build dependency graph and topological sort -------------------------
    order = _topo_sort_plans(plan_defs, plan_registry)
    compiled: dict[str, 'Plan'] = {}

    for name in order:
        pdef = plan_defs[name]
        try:
            plan = compile_plan(pdef, tool_registry, plan_registry=plan_registry)
            compiled[name] = plan
            # Only register plans that declare outputs (i.e. can be invoked as sub-plans).
            if pdef.outputs:
                plan_registry.register(name, plan, pre_defined=is_built_in)
        except Exception as exc:
            exc.add_note(f"Error compiling plan '{name}'")
            raise

    return compiled


def _topo_sort_plans(plan_defs: dict[str, PlanDef], plan_registry: PlanRegistry) -> list[str]:
    """Return plan names in topological order (dependencies first).

    Raises :class:`ValueError` on cycles or missing dependencies.
    """
    # Validate that all uses references exist
    for name, pdef in plan_defs.items():
        for dep in pdef.uses:
            if dep not in plan_defs and not plan_registry.has(dep):
                raise ValueError(
                    f"Plan '{name}' uses '{dep}', which is not defined; available plans: {list(plan_defs.keys()) + list(plan_registry._plans.keys())}"
                )

    # Kahn's algorithm
    in_degree: dict[str, int] = {n: 0 for n in plan_defs}
    dependents: dict[str, list[str]] = {n: [] for n in plan_defs}
    for name, pdef in plan_defs.items():
        for dep in pdef.uses:
            if dep not in plan_defs:
                continue  # dependency is pre-registered, not part of this graph
            in_degree[name] += 1
            dependents[dep].append(name)

    queue = [n for n, d in in_degree.items() if d == 0]
    order: list[str] = []
    while queue:
        n = queue.pop(0)
        order.append(n)
        for dep in dependents[n]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(order) != len(plan_defs):
        remaining = set(plan_defs) - set(order)
        raise ValueError(
            f"Cyclic dependency among plans: {remaining}. "
            f"Recursive plans are not allowed."
        )
    return order


def parse_plan(name: str, text: str) -> PlanDef:
    """Extract a :class:`PlanDef` from a plan written in the Anchor DSL.

    All expression strings (guards, updates, arguments, initial values)
    are kept as raw strings — :func:`compile_plan` handles parsing them.
    """
    src = text
    text = _strip_comments(text)

    variables: dict[str, str] = {}
    initial_ctx: dict[str, Any] = {}
    input_names: list[str] = []
    requires: list[str] = []
    ensures: list[str] = []
    accepting: list[str] = []
    halting: list[str] = []
    transitions: list[TransitionDef] = []
    state_order: list[str] = []  # tracks declaration order
    uses: list[str] = []
    outputs: dict[str, str] = {}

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

        # --- ``uses name1, name2`` declaration (line-level, no block) ---
        if text[pos:].startswith("uses ") or text[pos:].startswith("uses\t"):
            eol = text.find("\n", pos)
            if eol == -1:
                eol = len(text)
            rest = text[pos + 5 : eol].strip()
            uses.extend(n.strip() for n in rest.split(",") if n.strip())
            pos = eol
            continue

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
                # Non-identifier character at current position
                snippet = text[pos:pos+30].split("\n")[0]
                raise ValueError(
                    f"Unexpected character at position {pos}: {snippet!r}.\n"
                    f"Fix: expected a block name (state, inputs, vars, outputs) or "
                    f"a terminal declaration (accepting, halting). Remove stray characters."
                )
            name = m.group(1)
            after_name = pos + m.end()
            # Skip whitespace to find '{'
            brace_pos = after_name
            while brace_pos < len(text) and text[brace_pos].isspace():
                brace_pos += 1
            if brace_pos >= len(text) or text[brace_pos] != "{":
                snippet = text[pos:brace_pos+10].split("\n")[0]
                raise ValueError(
                    f"Expected '{{' after identifier '{name}' at position {pos}, got: {snippet!r}.\n"
                    f"Fix: if '{name}' is a state, it must be followed by '{{ ... }}'. "
                    f"If it is a terminal state, use 'accepting {name}' or 'halting {name}' "
                    f"on its own line (no braces)."
                )
            close = _find_matching_brace(text, brace_pos)
            body = text[brace_pos + 1 : close]
            pos = close + 1

            if name == "inputs":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    # ``name: type [= expr]``
                    if ":" not in line:
                        raise ValueError(
                            f"Expected 'name: type' in inputs block, but no ':' found in: {line!r}"
                        )
                    colon = line.index(":")
                    var_name = line[:colon].strip()
                    rest = line[colon + 1 :]
                    eq_match = _re.search(r"\s*=\s*", rest)
                    if eq_match is None:
                        # Type-only declaration (sub-plan input, no concrete value)
                        type_str = rest.strip()
                        variables[var_name] = type_str
                    else:
                        type_str = rest[: eq_match.start()].strip()
                        expr_str = rest[eq_match.end() :].strip()
                        variables[var_name] = type_str
                        initial_ctx[var_name] = expr_str
                    input_names.append(var_name)
            elif name == "requires":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    requires.append(line)
            elif name == "ensures":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    ensures.append(line)
            elif name == "vars":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    # ``name: type``
                    if ":" not in line:
                        raise ValueError(
                            f"Expected 'name: type' in vars block, but no ':' found in: {line!r}"
                        )
                    colon = line.index(":")
                    var_name = line[:colon].strip()
                    type_str = line[colon + 1 :].strip()
                    variables[var_name] = type_str
            elif name == "outputs":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    # ``name: type``
                    if ":" not in line:
                        raise ValueError(
                            f"Expected 'name: type' in outputs block, but no ':' found in: {line!r}"
                        )
                    colon = line.index(":")
                    var_name = line[:colon].strip()
                    type_str = line[colon + 1 :].strip()
                    outputs[var_name] = type_str
                    # Output variables are also plan variables
                    variables[var_name] = type_str
            else:
                # State block
                _register_state(name)
                try:
                    for tdef in _parse_state_block(name, body):
                        _register_state(tdef.dst)
                        transitions.append(tdef)
                except ValueError as exc:
                    raise ValueError(
                        f"In state '{name}': {exc}"
                    ) from exc

    initial_state = state_order[0] if state_order else ""

    return PlanDef(
        name=name,
        states=state_order,
        initial_state=initial_state,
        accepting=accepting,
        halting=halting,
        variables=variables,
        transitions=transitions,
        initial_ctx=initial_ctx,
        input_names=input_names,
        requires=requires,
        ensures=ensures,
        uses=uses,
        outputs=outputs,
        source=src,
    )
