"""
Utilities for converting Python data models (Pydantic BaseModel or dataclasses)
to Z3 user-defined datatypes.

Usage
-----
    from anchor.api.data_model_transformer import to_z3_datatype

    # Simple model — no type_map needed
    GiftCardSort = to_z3_datatype(GiftCard)

    # Nested model — pass pre-built sorts in type_map
    PaymentSort = to_z3_datatype(PaymentMethod, type_map={GiftCard: GiftCardSort})
"""
from __future__ import annotations

import dataclasses
import inspect
import typing
from typing import Any, Literal, Union, get_args, get_origin

import z3


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def to_z3_datatype(
    DataModelCls: type,
    type_map: dict[type, z3.SortRef] | None = None,
) -> z3.DatatypeSortRef:
    """Convert a Pydantic BaseModel or dataclass to a Z3 user-defined datatype.

    The resulting datatype has a single constructor ``mk_<ClassName>`` with one
    accessor per field.  For example, given::

        class GiftCard(BaseModel):
            source: Literal["gift_card"] = ...
            amount: float = ...
            id: str = ...

    the returned sort is equivalent to::

        GiftCard = z3.Datatype("GiftCard")
        GiftCard.declare("mk_GiftCard",
            ("source", z3.StringSort()),
            ("amount", z3.RealSort()),
            ("id",     z3.StringSort()),
        )
        GiftCard = GiftCard.create()

    Parameters
    ----------
    DataModelCls : type
        The data model class to convert.  Must be a Pydantic ``BaseModel``
        subclass or a ``dataclass``.
    type_map : dict[type, z3.SortRef] | None
        Optional mapping from Python types to Z3 sorts.  Use this to supply
        pre-built sorts for nested custom models so they are not re-created::

            AddressSort = to_z3_datatype(Address)
            UserSort    = to_z3_datatype(User, type_map={Address: AddressSort})

    Returns
    -------
    z3.DatatypeSortRef
        A Z3 ``DatatypeSortRef`` for ``DataModelCls``.

    Raises
    ------
    TypeError
        If ``DataModelCls`` is not a recognised data model, if a field has no
        annotation or is typed as ``Any``, if a generic collection (``list``,
        ``dict``) lacks type arguments, or if a field type cannot otherwise be
        mapped to a Z3 sort.
    """
    if type_map is None:
        type_map = {}

    fields = _extract_fields(DataModelCls)
    dt = z3.Datatype(DataModelCls.__name__)
    accessors = [
        (fname, _type_to_sort(ftype, type_map))
        for fname, ftype in fields
    ]
    dt.declare(f"mk_{DataModelCls.__name__}", *accessors)
    return dt.create()


# ---------------------------------------------------------------------------
# Field extraction
# ---------------------------------------------------------------------------

def _extract_fields(cls: type) -> list[tuple[str, Any]]:
    """Return ``(name, annotation)`` pairs for every field of *cls*.

    Supports Pydantic v2 (``model_fields``), Pydantic v1 (``__fields__``),
    and ``dataclasses.dataclass``.
    """
    # Pydantic v2
    if hasattr(cls, "model_fields"):
        return [
            (name, info.annotation)
            for name, info in cls.model_fields.items()
        ]
    # Pydantic v1
    if hasattr(cls, "__fields__"):
        return [
            (name, field.outer_type_)
            for name, field in cls.__fields__.items()
        ]
    # dataclass
    if dataclasses.is_dataclass(cls):
        hints = typing.get_type_hints(cls)
        return [(f.name, hints.get(f.name, f.type)) for f in dataclasses.fields(cls)]
    raise TypeError(
        f"{cls.__name__!r} is not a Pydantic BaseModel subclass or dataclass"
    )


# ---------------------------------------------------------------------------
# Type → Z3 sort mapping
# ---------------------------------------------------------------------------

def _type_to_sort(py_type: Any, type_map: dict[type, z3.SortRef]) -> z3.SortRef:
    """Map a Python type annotation to a Z3 sort.

    All type arguments are mandatory — bare generics (``list``, ``dict``) and
    unannotated fields (``None``, ``Any``) are rejected with ``TypeError``
    to prevent unsound downstream analysis.

    Resolution order
    ----------------
    1. Direct lookup in *type_map*.
    2. ``Optional[X]`` / ``Union[X, None]``→ sort of ``X``.
    3. ``Literal[...]``                    → ``StringSort``.
    4. Python primitives                   → corresponding Z3 primitive sort.
    5. ``list[X]``                         → ``ArraySort(IntSort, sort(X))``.
    6. ``dict[K, V]``                      → ``ArraySort(sort(K), sort(V))``.
    7. Nested data model / dataclass       → recursively call ``to_z3_datatype``.
    """
    # 1. type_map lookup (handles pre-built custom sorts)
    if py_type is not None and py_type in type_map:
        return type_map[py_type]

    # Reject missing / opaque annotations upfront
    if py_type is None:
        raise TypeError(
            "Field has no type annotation. "
            "All fields must be fully typed for sound Z3 translation."
        )
    if py_type is Any:
        raise TypeError(
            "Field annotated as 'Any' is not allowed. "
            "Use a concrete type so the Z3 sort can be determined."
        )

    origin = get_origin(py_type)
    args = get_args(py_type)

    # 2. Optional[X] or Union[X, None]
    if origin is Union:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _type_to_sort(non_none[0], type_map)
        raise TypeError(
            f"Cannot map multi-type Union {py_type!r} to a single Z3 sort. "
            "Provide an explicit entry in type_map."
        )

    # 3. Literal[...] — treat values as strings
    if origin is Literal:
        return z3.StringSort()

    # Reject bare generics before primitive checks
    if py_type is list:
        raise TypeError(
            "Bare 'list' is not allowed; use 'list[X]' with a concrete element type."
        )
    if py_type is dict:
        raise TypeError(
            "Bare 'dict' is not allowed; use 'dict[K, V]' with concrete key and value types."
        )

    # 4. Primitives
    if py_type is int:
        return z3.IntSort()
    if py_type is float:
        return z3.RealSort()
    if py_type is str:
        return z3.StringSort()
    if py_type is bool:
        return z3.BoolSort()

    # 5. list[X] — element type is mandatory
    if origin is list:
        if not args:
            raise TypeError(
                "Bare 'list' is not allowed; use 'list[X]' with a concrete element type."
            )
        return z3.ArraySort(z3.IntSort(), _type_to_sort(args[0], type_map))

    # 6. dict[K, V] — both key and value types are mandatory
    if origin is dict:
        if len(args) < 2:
            raise TypeError(
                "Bare 'dict' is not allowed; use 'dict[K, V]' with concrete key and value types."
            )
        return z3.ArraySort(
            _type_to_sort(args[0], type_map),
            _type_to_sort(args[1], type_map),
        )

    # 7. Nested data model — recurse
    if inspect.isclass(py_type) and _is_data_model(py_type):
        return to_z3_datatype(py_type, type_map)

    raise TypeError(
        f"Cannot map Python type {py_type!r} to a Z3 sort. "
        "Provide an explicit entry in type_map if this is a custom type."
    )


def _is_data_model(cls: type) -> bool:
    """Return True if *cls* is a Pydantic model or dataclass."""
    return (
        dataclasses.is_dataclass(cls)
        or hasattr(cls, "model_fields")
        or hasattr(cls, "__fields__")
    )
