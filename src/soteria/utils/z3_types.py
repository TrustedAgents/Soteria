"""Z3 type encodings for lists and dicts.

Lists:  ListArr_T   = { mk_list(list_elems: Array(Int, T), list_len: Int) }
Dicts:  DictMap_K_V = { mk_dict(dict_vals: Array(K, V), dict_keys: Array(K, Bool)) }

Also contains list higher-order operation helpers (map, fold, count, indexof)
and their axiomatizations.

This module has NO soteria dependencies — only z3 and re.
"""
from __future__ import annotations

import re
from typing import Any

import z3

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


def reset_solver(*, reset_maps: bool = True) -> None:
    """Reset the global Z3 solver to reclaim memory between tasks.

    Call this between independent verification runs to prevent Z3
    internal state from accumulating and eventually causing a crash.

    Parameters
    ----------
    reset_maps : bool
        If True (default), also clear the seq_map / seq_mapi UF
        registry.  Pass False when the solver is reset after
        verification but the plan will be executed next — the
        runtime needs the ``__map_N`` lambdas for concrete evaluation.
    """
    global _solver
    _solver.reset()
    _solver.set("timeout", 5000)
    if reset_maps:
        reset_map_registry()


# ---------------------------------------------------------------------------
# List / dictionary sort factories and operations
#
# Both lists and dicts are modelled as Z3 Datatypes wrapping native Arrays
# so that the solver can use the efficient Array decision procedure.
#
#   ListArr_T   = { mk_list(list_elems: Array(Int, T), list_len: Int) }
#   DictMap_K_V = { mk_dict(dict_vals: Array(K, V), dict_keys: Array(K, Bool)) }
# ---------------------------------------------------------------------------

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


# ---- Axiomatized: seq_map / seq_mapi --------------------------------------
#
# Each seq_map/seq_mapi call produces a unique uninterpreted function
# application ``__map_N(s)`` where ``s`` is the source list.  The function
# is uninterpreted — the solver sees it as opaque, constrained only by
# axioms (length preservation + element-wise correspondence).
#
# Wrapping the source list as an argument (rather than using a bare Const)
# ensures that ``z3.substitute`` propagates concrete values into the map
# expression, which is critical for runtime evaluation via ``eval_z3``.
#
# A side-table (_map_registry) maps the function name to the lambda so
# that ``eval_z3`` can compute the map concretely at runtime.

_map_counter = 0
"""Module-level counter for generating unique seq_map UF names.

**Thread safety**: Not thread-safe. Do not use from concurrent threads
without external synchronization.  Single-threaded planning is assumed.
"""

# Maps function name → (lam, is_mapi)
_map_registry: dict[str, tuple[z3.ExprRef, bool]] = {}

# Names of protected entries — preserved across reset_map_registry() calls.
# Populated by protect_map_registry() after pre-defined (built-in) sub-plans
# have been compiled; prevents reset from wiping UFs that sub-plans still
# reference at runtime.
_map_protected: set[str] = set()


def _map_registry_lookup(name: str):
    """Look up a map function for runtime evaluation. Returns None if not found."""
    return _map_registry.get(name)


def protect_map_registry() -> None:
    """Mark every currently-registered map UF as protected from reset.

    Call once after compiling pre-defined / built-in sub-plans so their
    ``__map_N`` / ``__mapi_N`` entries survive subsequent
    :func:`reset_map_registry` calls.  Without this, resets between planner
    retries (or at task boundaries via :func:`reset_solver`) erase entries
    that sub-plan transitions still reference, causing runtime evaluation
    failures when an update contains ``__map_N(concrete_list)``.
    """
    _map_protected.update(_map_registry.keys())


def _map_index(name: str) -> int:
    """Return the integer suffix of a ``__map_N`` / ``__mapi_N`` name, or 0."""
    try:
        return int(name.rsplit("_", 1)[-1])
    except ValueError:
        return 0


def reset_map_registry() -> None:
    """Clear transient (non-protected) map UFs.

    Entries marked via :func:`protect_map_registry` are preserved; the
    counter is reset to the highest protected index so that newly
    generated names remain unique.  Call between planning trials to
    prevent unbounded memory growth without invalidating built-in
    sub-plans.
    """
    global _map_counter
    for k in [k for k in _map_registry if k not in _map_protected]:
        del _map_registry[k]
    _map_counter = max((_map_index(k) for k in _map_protected), default=0)


def list_map_expr(
    lam: z3.ExprRef, s: z3.ExprRef, result_elem_sort: z3.SortRef,
) -> tuple[z3.ExprRef, list[z3.BoolRef]]:
    """Build ``seq_map(lam, s)`` as an axiomatized UF application.

    Returns ``(result, axioms)`` where *result* is ``__map_N(s)`` — a
    unique uninterpreted function applied to the source list — and
    *axioms* encode:

    1. ``list_len(result) == list_len(s)``
    2. ``ForAll i, 0 <= i < list_len(s) => result[i] == lam(s[i])``

    The solver sees ``__map_N`` as uninterpreted and reasons only via
    the axioms.  Concrete evaluation at runtime is handled by
    ``eval_z3`` which recognizes the ``__map_`` prefix.
    """
    global _map_counter
    _map_counter += 1
    result_ls = list_sort(result_elem_sort)
    fn_name = f"__map_{_map_counter}"
    fn = z3.Function(fn_name, s.sort(), result_ls)
    result = fn(s)

    _map_registry[fn_name] = (lam, False)

    src_elems = list_elems(s)
    src_len = list_len(s)

    len_ax = list_len(result) == src_len

    i = z3.FreshInt("mi")
    elem_ax = z3.ForAll(
        [i],
        z3.Implies(
            z3.And(i >= 0, i < src_len),
            list_get(result, i) == _apply_z3_lambda(lam, z3.Select(src_elems, i)),
        ),
    )

    return result, [len_ax, elem_ax]


def list_mapi_expr(
    lam: z3.ExprRef, s: z3.ExprRef, result_elem_sort: z3.SortRef,
) -> tuple[z3.ExprRef, list[z3.BoolRef]]:
    """Build ``seq_mapi(lam, s)`` as an axiomatized UF application.

    Like :func:`list_map_expr` but the lambda receives ``(index, element)``.
    """
    global _map_counter
    _map_counter += 1
    result_ls = list_sort(result_elem_sort)
    fn_name = f"__mapi_{_map_counter}"
    fn = z3.Function(fn_name, s.sort(), result_ls)
    result = fn(s)

    _map_registry[fn_name] = (lam, True)

    src_elems = list_elems(s)
    src_len = list_len(s)

    len_ax = list_len(result) == src_len

    i = z3.FreshInt("mi")
    elem_ax = z3.ForAll(
        [i],
        z3.Implies(
            z3.And(i >= 0, i < src_len),
            list_get(result, i) == _apply_z3_lambda(lam, i, z3.Select(src_elems, i)),
        ),
    )

    return result, [len_ax, elem_ax]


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

def _apply_z3_lambda(lam: z3.ExprRef, *args: z3.ExprRef) -> z3.ExprRef:
    """Apply a Z3 Lambda (which is an Array) to arguments via Select.

    A multi-binder Lambda([x, y], body) creates a multi-index Array,
    so we pass all indices to a single Select call.
    """
    return z3.Select(lam, *args)

