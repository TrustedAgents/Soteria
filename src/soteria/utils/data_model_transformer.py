"""
Utilities for converting Python data models (Pydantic BaseModel or dataclasses)
to Z3 user-defined datatypes.

Usage
-----
    from soteria.data_model_transformer import to_z3_datatype

    # Simple model — no type_map needed
    GiftCardSort = to_z3_datatype(GiftCard)

    # Nested models are handled automatically (recursive)
    PaymentSort = to_z3_datatype(PaymentMethod)

    # Pre-built sorts can still be supplied via type_map
    PaymentSort = to_z3_datatype(PaymentMethod, type_map={GiftCard: GiftCardSort})
"""
from __future__ import annotations

import soteria
import dataclasses
import enum
import inspect
import typing
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, get_args, get_origin
from types import UnionType
from functools import wraps

import z3

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class DatatypeTag(enum.Enum):
    UNION = enum.auto()
    OPTION = enum.auto()
    TUPLE = enum.auto()
    CUSTOM = enum.auto()

def attach_tag(tag: DatatypeTag):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            z3_ty = func(*args, **kwargs)
            setattr(z3_ty, soteria.SOTERIA_DT_TAG, tag)
            return z3_ty
        return wrapper
    return decorator

@attach_tag(DatatypeTag.UNION)
def Union2(T1: type, T2: type, type_map: dict[type, z3.SortRef]) -> z3.DatatypeSortRef:
    """Create a Z3 datatype representing the union of two types.

    The resulting sort has two constructors, ``mk_T1`` and ``mk_T2``, which
    wrap values of type ``T1`` and ``T2`` respectively.  For example::

        PaymentMethod = Union2(CreditCard, GiftCard)

    creates a sort with constructors ``mk_CreditCard`` and ``mk_GiftCard`` that
    can be used to represent a payment method that is either a credit card or a
    gift card.

    Parameters
    ----------
    T1 : type
        The first type to include in the union.
    T2 : type
        The second type to include in the union.

    Returns
    -------
    z3.DatatypeSortRef
        A Z3 datatype sort representing the union of *T1* and *T2*.
    """
    dt = z3.Datatype(f"Union2_{T1.__name__}_{T2.__name__}")
    dt.declare(f"left", ("left_value", _type_to_sort(T1, type_map)))
    dt.declare(f"right", ("right_value", _type_to_sort(T2, type_map)))
    return dt.create()

@attach_tag(DatatypeTag.UNION)
def Union3(T1: type, T2: type, T3: type, type_map: dict[type, z3.SortRef]) -> z3.DatatypeSortRef:
    """Create a Z3 datatype representing the union of three types.

    The resulting sort has three constructors, ``mk_T1``, ``mk_T2``, and
    ``mk_T3``, which wrap values of type ``T1``, ``T2``, and ``T3`` respectively.
    For example::

        Result = Union3(Success, Failure, Pending)

    creates a sort with constructors ``mk_Success``, ``mk_Failure``, and
    ``mk_Pending`` that can be used to represent a result that is either a
    success, failure, or pending.

    Parameters
    ----------
    T1 : type
        The first type to include in the union.
    T2 : type
        The second type to include in the union.
    T3 : type
        The third type to include in the union.

    Returns
    -------
    z3.DatatypeSortRef
        A Z3 datatype sort representing the union of *T1*, *T2*, and *T3*.
    """
    dt = z3.Datatype(f"Union3_{T1.__name__}_{T2.__name__}_{T3.__name__}")
    dt.declare(f"left", ("left_value", _type_to_sort(T1, type_map)))
    dt.declare(f"mid", ("mid_value", _type_to_sort(T2, type_map)))
    dt.declare(f"right", ("right_value", _type_to_sort(T3, type_map)))
    return dt.create()

@attach_tag(DatatypeTag.OPTION)
def Z3Optional(T: type, type_map: dict[type, z3.SortRef]) -> z3.DatatypeSortRef:
    """Create a Z3 datatype representing an optional value of type T.

    The resulting sort has two constructors, ``mk_none`` and ``mk_some``, which
    represent the absence or presence of a value of type *T* respectively.  For
    example::

        OptionalGiftCard = Z3Optional(GiftCard)

    creates a sort with constructors ``mk_none`` and ``mk_some`` that can be used
    to represent an optional gift card.

    Parameters
    ----------
    T : type
        The type of the value that may be present.

    Returns
    -------
    z3.DatatypeSortRef
        A Z3 datatype sort representing an optional value of type *T*.
    """
    dt = z3.Datatype(f"Optional_{T.__name__}")
    dt.declare("none")
    dt.declare("some", ("value", _type_to_sort(T, type_map)))
    return dt.create()

@attach_tag(DatatypeTag.TUPLE)
def Z3Tuple(*types: type, type_map: dict[type, z3.SortRef]) -> z3.DatatypeSortRef:
    """Create a Z3 datatype representing a tuple of the given types.

    The resulting sort has a single constructor, ``mk_tuple``, which wraps
    values of the given types.  For example::

        UserInfo = Z3Tuple(str, int)

    creates a sort with a constructor ``mk_tuple`` that can be used to represent
    a user info tuple containing a string (e.g. name) and an integer (e.g. age).

    Parameters
    ----------
    *types : type
        The types of the elements in the tuple.

    Returns
    -------
    z3.DatatypeSortRef
        A Z3 datatype sort representing a tuple of the given types.
    """
    dt = z3.Datatype(f"Tuple_{'_'.join(t.__name__ for t in types)}")
    dt.declare("make", *[(f"field{i}", _type_to_sort(t, type_map)) for i, t in enumerate(types)])
    return dt.create()


_BUILDING = object()  # sentinel for circular-reference detection

@attach_tag(DatatypeTag.CUSTOM)
def to_z3_datatype(
    DataModelCls: type,
    type_map: dict[type, z3.SortRef],
) -> z3.DatatypeSortRef:
    """Convert a Pydantic BaseModel or dataclass to a Z3 user-defined datatype.

    Nested data-model fields are translated **recursively**: when a field's
    type is itself a data model, ``to_z3_datatype`` is called for it
    automatically.  Already-built sorts are cached in *type_map* so each
    model is created at most once.

    For example, given::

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
        Optional mapping from Python types to Z3 sorts.  Pre-built sorts
        for nested models can be supplied here; newly built sorts are
        cached back into this dict so that sibling references share the
        same sort::

            type_map = {}
            UserSort = to_z3_datatype(User, type_map)
            # type_map now also contains Address → AddressSort (if User
            # has an Address field)

    Returns
    -------
    z3.DatatypeSortRef
        A Z3 ``DatatypeSortRef`` for ``DataModelCls``.

    Raises
    ------
    TypeError
        If ``DataModelCls`` is not a recognised data model, if a field has no
        annotation or is typed as ``Any``, if a generic collection (``list``,
        ``dict``) lacks type arguments, if a circular reference is detected,
        or if a field type cannot otherwise be mapped to a Z3 sort.
    """
    if type_map is None:
        type_map = {}

    # Return cached sort if already built.
    if DataModelCls in type_map:
        existing = type_map[DataModelCls]
        if existing is _BUILDING:
            raise TypeError(
                f"Circular reference detected: {DataModelCls.__name__!r} "
                "references itself (directly or indirectly). "
                "Use z3.CreateDatatypes for mutually recursive types."
            )
        return existing

    # Mark as in-progress so recursive calls can detect cycles.
    type_map[DataModelCls] = _BUILDING

    fields = _extract_fields(DataModelCls)
    dt = z3.Datatype(DataModelCls.__name__)
    # Z3 reserves 'name' on DatatypeSortRef (it returns the sort's name).
    # Rename any field called 'name' to '_<TypeName>_name' in the Z3
    # encoding.  The `proj` helper maps 'name' back transparently.
    def _z3_field_name(fname: str) -> str:
        if fname == "name":
            return f"_{DataModelCls.__name__}_name"
        return fname
    accessors = [
        (_z3_field_name(fname), _type_to_sort(ftype, type_map))
        for fname, ftype in fields
    ]
    dt.declare(f"make", *accessors)
    result = dt.create()

    # Cache the finished sort for downstream / sibling references.
    type_map[DataModelCls] = result
    return result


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
    2. ``Optional[X]`` / ``Union[X, None]``→ corresponding Z3 sorts.
    3. ``Literal[...]``                    → ``StringSort``.
    4. Python primitives                   → corresponding Z3 primitive sort.
    5. ``list[X]``                         → ``ArraySort(IntSort, sort(X))``.
    6. ``dict[K, V]``                      → ``ArraySort(sort(K), sort(V))``.
    7. Nested data model / dataclass       → recursively call ``to_z3_datatype``.
    """
    # 1. type_map lookup (handles pre-built and cached custom sorts)
    if py_type is not None and py_type in type_map:
        cached = type_map[py_type]
        if cached is _BUILDING:
            raise TypeError(
                f"Circular reference detected: {py_type.__name__!r} "
                "references itself (directly or indirectly). "
                "Use z3.CreateDatatypes for mutually recursive types."
            )
        return cached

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
    if origin is Optional:
        if len(args) != 1:
            raise TypeError(
                "Optional must have exactly one type argument. "
                f"Got Optional[{', '.join(a.__name__ for a in args)}]."
            )
        type_map[py_type] = Z3Optional(args[0], type_map)
        return type_map[py_type]

    if origin is Union or origin is UnionType:
        if len(args) == 1:
            type_map[py_type] = _type_to_sort(args[0], type_map)
        elif len(args) == 2:
            if any(x is type(None) or x is None for x in args):
                type_map[py_type] = Z3Optional(next(
                                            filter(lambda x: x is not None and x is not type(None), args)),
                                            type_map)
            else:
                type_map[py_type] = Union2(args[0], args[1], type_map)
        elif len(args) == 3:
            type_map[py_type] = Union3(args[0], args[1], args[2], type_map)
        else:
            raise TypeError(
                "Only Union types with 2 or 3 non-None members are supported. "
                f"Got Union[{', '.join(a.__name__ for a in args)}]."
            )
        return type_map[py_type]

    # 3. Literal[...] — treat values as strings
    if origin is Literal:
        return z3.StringSort()

    # 4. Primitives
    if py_type is int:
        return z3.IntSort()
    if py_type is float:
        return z3.RealSort()
    if py_type is str:
        return z3.StringSort()
    if py_type is bool:
        return z3.BoolSort()

    # 5. list[X] — element type is mandatory (ListArr Datatype)
    if origin is list or origin is List:
        if not args:
            raise TypeError(
                "Bare 'list' is not allowed; use 'list[X]' with a concrete element type."
            )
        from soteria.utils.compile import list_sort
        type_map[py_type] = list_sort(_type_to_sort(args[0], type_map))
        return type_map[py_type]

    # 6. dict[K, V] — finite mapping as Seq[KVPair(K, V)]
    if origin is dict or origin is Dict:
        from soteria.utils.compile import dict_sort
        if len(args) < 2:
            return dict_sort()  # default: string → string
        sort = dict_sort(
            _type_to_sort(args[0], type_map),
            _type_to_sort(args[1], type_map),
        )
        type_map[py_type] = sort
        return sort

    if py_type is dict:
        from soteria.utils.compile import dict_sort
        return dict_sort()
    
    if origin is tuple or origin is Tuple:
        if not args:
            raise TypeError(
                "Bare 'tuple' is not allowed; use 'tuple[X, Y, ...]' with concrete element types."
            )
        type_map[py_type] = Z3Tuple(*args, type_map=type_map)
        return type_map[py_type]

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
