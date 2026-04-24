"""Z3 Sort → Dafny type-string translation.

Translates Z3 ``SortRef`` objects (as created by ``z3_types.py`` and
``data_model_transformer.py``) into Dafny type syntax strings, and
accumulates any datatype declarations needed in the emitted ``.dfy`` file.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import z3

from soteria.utils.z3_types import (
    is_list_sort, list_elem_sort,
    is_dict_sort, dict_key_sort, dict_val_sort,
)


@dataclass
class DeclTracker:
    """Accumulates Dafny datatype declarations in dependency order.

    Each declaration is stored as ``(sort_name, dafny_source)`` and emitted
    exactly once.  The tracker is passed through recursive ``z3_sort_to_dafny``
    calls so that nested types are declared before their parents.
    """
    _seen: set[str] = field(default_factory=set)
    _decls: list[tuple[str, str]] = field(default_factory=list)

    def has(self, name: str) -> bool:
        return name in self._seen

    def add(self, name: str, source: str) -> None:
        if name not in self._seen:
            self._seen.add(name)
            self._decls.append((name, source))

    def declarations(self) -> list[str]:
        """Return ordered Dafny datatype declaration strings."""
        return [src for _, src in self._decls]


def z3_sort_to_dafny(sort: z3.SortRef, decls: DeclTracker) -> str:
    """Translate a Z3 sort into a Dafny type string.

    Primitive sorts map directly.  Compound sorts (ListArr, DictMap,
    Optional, Tuple, Union, custom datatypes) are translated recursively
    and their declarations are registered in *decls*.
    """
    # --- Primitives ---
    kind = sort.kind()
    if kind == z3.Z3_INT_SORT:
        return "int"
    if kind == z3.Z3_REAL_SORT:
        return "real"
    if kind == z3.Z3_BOOL_SORT:
        return "bool"
    # StringSort is SeqSort(BvSort(8)) in Z3
    if kind == z3.Z3_SEQ_SORT:
        return "string"

    # --- ListArr_T → seq<T> ---
    if is_list_sort(sort):
        elem = list_elem_sort(sort)
        elem_dfy = z3_sort_to_dafny(elem, decls)
        return f"seq<{elem_dfy}>"

    # --- DictMap_K_V → map<K, V> ---
    if is_dict_sort(sort):
        k = dict_key_sort(sort)
        v = dict_val_sort(sort)
        k_dfy = z3_sort_to_dafny(k, decls)
        v_dfy = z3_sort_to_dafny(v, decls)
        return f"map<{k_dfy}, {v_dfy}>"

    # --- Datatype sorts (Optional, Tuple, Union2/3, custom) ---
    if isinstance(sort, z3.DatatypeSortRef):
        return _translate_datatype(sort, decls)

    # --- Raw Array(Int, T) → seq<T> (from fields not wrapped in ListArr) ---
    if kind == z3.Z3_ARRAY_SORT:
        domain = sort.domain()
        range_sort = sort.range()
        if domain == z3.IntSort():
            return f"seq<{z3_sort_to_dafny(range_sort, decls)}>"
        return f"map<{z3_sort_to_dafny(domain, decls)}, {z3_sort_to_dafny(range_sort, decls)}>"

    raise ValueError(f"Unsupported Z3 sort for Dafny translation: {sort} (kind={kind})")


def _translate_datatype(sort: z3.DatatypeSortRef, decls: DeclTracker) -> str:
    """Translate a Z3 DatatypeSortRef into a Dafny datatype, registering
    the declaration in *decls* if not already present."""
    name = sort.name()

    # Optional_T → datatype Option_T = None_ | Some_(value: T)
    if name.startswith("Optional_"):
        return _translate_optional(sort, decls)

    # Tuple_X_Y_... → datatype Tuple_X_Y = make(field0: X, field1: Y, ...)
    if name.startswith("Tuple_"):
        return _translate_tuple(sort, decls)

    # Union2_L_R → datatype Union2_L_R = Left(l: L) | Right(r: R)
    if name.startswith("Union2_"):
        return _translate_union2(sort, decls)

    # Union3_A_B_C → datatype Union3_A_B_C = First(a: A) | Second(b: B) | Third(c: C)
    if name.startswith("Union3_"):
        return _translate_union3(sort, decls)

    # PResult types from sub-plan invocations (multi-constructor: accepted | halted)
    if name.startswith("PResult_"):
        return _translate_multi_ctor(sort, decls)

    # Custom datatype (from to_z3_datatype)
    return _translate_custom(sort, decls)


# ---------------------------------------------------------------------------
# Optional
# ---------------------------------------------------------------------------

def _translate_optional(sort: z3.DatatypeSortRef, decls: DeclTracker) -> str:
    dfy_name = sort.name()
    if decls.has(dfy_name):
        return dfy_name

    # Optional has two constructors: none() and some(value: T)
    # Find the "some" constructor to get T's sort.
    inner_sort = _optional_inner_sort(sort)
    inner_dfy = z3_sort_to_dafny(inner_sort, decls)

    decls.add(dfy_name, (
        f"datatype {dfy_name} = None_{dfy_name} | Some_{dfy_name}(value: {inner_dfy})"
    ))
    return dfy_name


def _optional_inner_sort(sort: z3.DatatypeSortRef) -> z3.SortRef:
    """Extract the inner sort T from Optional_T."""
    for ci in range(sort.num_constructors()):
        ctor = sort.constructor(ci)
        if ctor.arity() == 1:
            return sort.accessor(ci, 0).range()
    raise ValueError(f"Cannot find inner sort for Optional: {sort.name()}")


# ---------------------------------------------------------------------------
# Tuple
# ---------------------------------------------------------------------------

def _translate_tuple(sort: z3.DatatypeSortRef, decls: DeclTracker) -> str:
    dfy_name = sort.name()
    if decls.has(dfy_name):
        return dfy_name

    # Single constructor "make" with fields field0, field1, ...
    ctor = sort.constructor(0)
    field_types = []
    for i in range(ctor.arity()):
        acc = sort.accessor(0, i)
        ft = z3_sort_to_dafny(acc.range(), decls)
        field_types.append(f"field{i}: {ft}")

    fields_str = ", ".join(field_types)
    decls.add(dfy_name, f"datatype {dfy_name} = make({fields_str})")
    return dfy_name


# ---------------------------------------------------------------------------
# Union2
# ---------------------------------------------------------------------------

def _translate_union2(sort: z3.DatatypeSortRef, decls: DeclTracker) -> str:
    dfy_name = sort.name()
    if decls.has(dfy_name):
        return dfy_name

    # Two constructors: left(left_value: L), right(right_value: R)
    l_sort = sort.accessor(0, 0).range()
    r_sort = sort.accessor(1, 0).range()
    l_dfy = z3_sort_to_dafny(l_sort, decls)
    r_dfy = z3_sort_to_dafny(r_sort, decls)

    decls.add(dfy_name, (
        f"datatype {dfy_name} = Left(left_value: {l_dfy}) | Right(right_value: {r_dfy})"
    ))
    return dfy_name


# ---------------------------------------------------------------------------
# Union3
# ---------------------------------------------------------------------------

def _translate_union3(sort: z3.DatatypeSortRef, decls: DeclTracker) -> str:
    dfy_name = sort.name()
    if decls.has(dfy_name):
        return dfy_name

    # Three constructors: left(left_value: A), mid(mid_value: B), right(right_value: C)
    a_sort = sort.accessor(0, 0).range()
    b_sort = sort.accessor(1, 0).range()
    c_sort = sort.accessor(2, 0).range()
    a_dfy = z3_sort_to_dafny(a_sort, decls)
    b_dfy = z3_sort_to_dafny(b_sort, decls)
    c_dfy = z3_sort_to_dafny(c_sort, decls)

    decls.add(dfy_name, (
        f"datatype {dfy_name} = Left(left_value: {a_dfy}) "
        f"| Mid(mid_value: {b_dfy}) | Right(right_value: {c_dfy})"
    ))
    return dfy_name


# ---------------------------------------------------------------------------
# Multi-constructor datatypes (PResult, etc.)
# ---------------------------------------------------------------------------

def _translate_multi_ctor(sort: z3.DatatypeSortRef, decls: DeclTracker) -> str:
    dfy_name = sort.name()
    if decls.has(dfy_name):
        return dfy_name

    ctors = []
    for ci in range(sort.num_constructors()):
        ctor = sort.constructor(ci)
        ctor_name = _sanitize_dafny_id(ctor.name())
        fields = []
        for ai in range(ctor.arity()):
            acc = sort.accessor(ci, ai)
            ft = z3_sort_to_dafny(acc.range(), decls)
            fields.append(f"{_sanitize_dafny_id(acc.name())}: {ft}")
        if fields:
            ctors.append(f"{ctor_name}({', '.join(fields)})")
        else:
            ctors.append(ctor_name)

    decls.add(dfy_name, f"datatype {dfy_name} = {' | '.join(ctors)}")
    return dfy_name


# ---------------------------------------------------------------------------
# Custom datatype (from to_z3_datatype — single constructor "make")
# ---------------------------------------------------------------------------

def _translate_custom(sort: z3.DatatypeSortRef, decls: DeclTracker) -> str:
    dfy_name = sort.name()
    if decls.has(dfy_name):
        return dfy_name

    ctor = sort.constructor(0)
    fields = []
    for i in range(ctor.arity()):
        acc = sort.accessor(0, i)
        field_name = _dafny_field_name(acc.name(), dfy_name)
        ft = z3_sort_to_dafny(acc.range(), decls)
        fields.append(f"{field_name}: {ft}")

    fields_str = ", ".join(fields)
    decls.add(dfy_name, f"datatype {dfy_name} = make({fields_str})")
    return dfy_name


def _dafny_field_name(z3_name: str, type_name: str) -> str:
    """Reverse the Z3 'name' field renaming.

    ``to_z3_datatype`` renames fields called ``name`` to
    ``_{TypeName}_name`` to avoid collision with ``DatatypeSortRef.name()``.
    We restore the original name for Dafny emission, prefixed with ``n_``
    to avoid Dafny keyword collision.
    """
    prefix = f"_{type_name}_name"
    if z3_name == prefix:
        return "n_name"
    return _sanitize_dafny_id(z3_name)


def _sanitize_dafny_id(name: str) -> str:
    """Make a string safe as a Dafny identifier."""
    out = name.replace("$", "d_").replace("!", "_").replace("-", "_")
    out = out.lstrip("_") or "v"
    if out in _DAFNY_RESERVED:
        return f"v_{out}"
    return out


_DAFNY_RESERVED = frozenset({
    "abstract", "allocated", "as", "assert", "assume", "bool",
    "break", "by", "calc", "case", "char", "class", "codatatype",
    "const", "constructor", "continue", "datatype", "decreases",
    "else", "ensures", "exists", "expect", "export", "extends",
    "false", "forall", "fresh", "function", "ghost", "if", "imap",
    "import", "in", "include", "int", "invariant", "is", "iset",
    "iterator", "label", "lemma", "map", "match", "method",
    "modifies", "modify", "module", "multiset", "nat", "new",
    "newtype", "null", "object", "old", "opened", "predicate",
    "print", "provides", "reads", "real", "refines", "requires",
    "return", "returns", "reveal", "reveals", "seq", "set",
    "string", "then", "this", "trait", "true", "twostate", "type",
    "unchanged", "var", "while", "witness", "yield", "yields",
})
