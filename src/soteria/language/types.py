"""Structural types with exact runtime checks and serializable definitions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from soteria.language.values import FrozenMap, Value, freeze


class Primitive(str, Enum):
    BOOL = "bool"
    INT = "int"
    STRING = "string"
    UNIT = "unit"


@dataclass(frozen=True, slots=True)
class SequenceType:
    element: Type

    def __post_init__(self) -> None:
        require_type(self.element)


@dataclass(frozen=True, slots=True)
class RecordType:
    fields: tuple[tuple[str, Type], ...] = ()

    def __post_init__(self) -> None:
        fields = tuple((name, typ) for name, typ in self.fields)
        if any(type(name) is not str or not name for name, _ in fields):
            raise ValueError("Field names must be nonempty strings")
        if len({name for name, _ in fields}) != len(fields):
            raise ValueError("Duplicate field name")
        for _, typ in fields:
            require_type(typ)
        object.__setattr__(self, "fields", tuple(sorted(fields)))


type Type = Primitive | SequenceType | RecordType


def require_type(typ: object) -> None:
    if not isinstance(typ, (Primitive, SequenceType, RecordType)):
        raise TypeError(f"Unsupported type definition: {typ!r}")


def conforms(value: Value, typ: Type) -> bool:
    require_type(typ)
    if isinstance(typ, Primitive):
        native = {
            Primitive.BOOL: bool,
            Primitive.INT: int,
            Primitive.STRING: str,
            Primitive.UNIT: type(None),
        }
        return type(value) is native[typ]
    if isinstance(typ, SequenceType):
        return type(value) is tuple and all(conforms(item, typ.element) for item in value)
    return (
        isinstance(value, FrozenMap)
        and set(value) == {name for name, _ in typ.fields}
        and all(conforms(value[name], field_type) for name, field_type in typ.fields)
    )


def _named(typ: Type) -> str:
    if isinstance(typ, Primitive):
        return {"string": "a string", "int": "an integer", "bool": "true or false"}.get(
            typ.value, typ.value
        )
    return "a list" if isinstance(typ, SequenceType) else "a record"


def mismatch(value: Value, typ: Type, path: str = "") -> str | None:
    """The first place where ``value`` does not conform to ``typ``, or None.

    The text names the place and what was expected there, never the value: a
    binding can hold data that a message should not repeat.
    """
    if conforms(value, typ):
        return None
    where = path or "the value"
    if isinstance(typ, Primitive):
        got = {bool: "true or false", int: "an integer", str: "a string", type(None): "nothing"}
        return f"{where} must be {_named(typ)}, not {got.get(type(value), 'another kind of value')}"
    if isinstance(typ, SequenceType):
        if type(value) is not tuple:
            return f"{where} must be a list"
        for index, item in enumerate(value):
            found = mismatch(item, typ.element, f"{path}[{index}]")
            if found:
                return found
        return None
    if not isinstance(value, FrozenMap):
        return f"{where} must be a record"
    names = [name for name, _ in typ.fields]
    missing = [name for name in names if name not in value]
    unknown = sorted(name for name in value if name not in names)
    prefix = f"{path}." if path else ""
    if missing:
        return f"{prefix}{missing[0]} is missing"
    if unknown:
        return f"{prefix}{unknown[0]} is not a field here; the fields are {', '.join(names)}"
    for name, field_type in typ.fields:
        found = mismatch(value[name], field_type, prefix + name)
        if found:
            return found
    return None


def type_data(typ: Type) -> Value:
    require_type(typ)
    if isinstance(typ, Primitive):
        return typ.value
    if isinstance(typ, SequenceType):
        return freeze({"sequence": type_data(typ.element)})
    return freeze({"record": {name: type_data(field) for name, field in typ.fields}})


def type_from_data(value: Value) -> Type:
    if type(value) is str:
        return Primitive(value)
    if isinstance(value, FrozenMap) and set(value) == {"sequence"}:
        return SequenceType(type_from_data(value["sequence"]))
    if (
        isinstance(value, FrozenMap)
        and set(value) == {"record"}
        and isinstance(value["record"], FrozenMap)
    ):
        return RecordType(
            tuple((name, type_from_data(item)) for name, item in value["record"].items())
        )
    raise ValueError("Invalid type encoding")


@dataclass(frozen=True, slots=True)
class TypeDefinition:
    id: str
    type: Type

    def __post_init__(self) -> None:
        if not self.id or type(self.id) is not str:
            raise ValueError("Type ID must be a nonempty string")
        require_type(self.type)
