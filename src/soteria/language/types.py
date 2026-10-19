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
