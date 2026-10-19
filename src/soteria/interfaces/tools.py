"""Tool declarations and contracts; executable functions are bound separately."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from soteria.language.encoding import expression_data
from soteria.language.expressions import Expr, infer_type, literal
from soteria.language.names import require_id
from soteria.language.types import (
    Primitive,
    RecordType,
    Type,
    TypeDefinition,
    require_type,
    type_data,
)
from soteria.language.values import Value, freeze


@dataclass(frozen=True, slots=True)
class ToolContract:
    requires: Expr = field(default_factory=lambda: literal(True))
    ensures: Expr = field(default_factory=lambda: literal(True))


@dataclass(frozen=True, slots=True)
class Effects:
    """Resource groups used for conservative observation invalidation.

    A wildcard means unknown/all resources. Unspecified metadata therefore
    cannot accidentally promise that an external operation has no effects.
    """

    reads: tuple[str, ...] = ("*",)
    writes: tuple[str, ...] = ("*",)

    def __post_init__(self) -> None:
        for attr in ("reads", "writes"):
            supplied = getattr(self, attr)
            if type(supplied) not in (tuple, list):
                raise TypeError("Resource groups must be a sequence of names")
            groups = tuple(supplied)
            if any(type(group) is not str or not group for group in groups):
                raise ValueError("Resource groups must be nonempty strings")
            object.__setattr__(self, attr, tuple(sorted(set(groups))))


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    id: str
    parameters: RecordType
    result: Type
    contract: ToolContract = field(default_factory=ToolContract)
    effects: Effects = field(default_factory=Effects)
    description: str = ""

    def __post_init__(self) -> None:
        require_id(self.id)
        if not isinstance(self.parameters, RecordType):
            raise TypeError("Tool parameters must form a record")
        require_type(self.result)
        if not isinstance(self.contract, ToolContract) or not isinstance(self.effects, Effects):
            raise TypeError("Tool contracts and effects must use public definition types")
        if type(self.description) is not str:
            raise TypeError("Tool description must be a string")
        pre_schema = {"args": self.parameters}
        post_schema = {**pre_schema, "result": self.result}
        for expr, schema in (
            (self.contract.requires, pre_schema),
            (self.contract.ensures, post_schema),
        ):
            if infer_type(expr, schema) != Primitive.BOOL:
                raise TypeError("Tool contract conditions must be boolean")


class ToolCatalog(Protocol):
    namespace: str
    version: str
    types: tuple[TypeDefinition, ...]
    tools: tuple[ToolDefinition, ...]


@dataclass(frozen=True, slots=True)
class ToolBinding:
    tool_id: str
    parameters: RecordType
    result: Type

    def __post_init__(self):
        require_id(self.tool_id)
        if not isinstance(self.parameters, RecordType):
            raise TypeError("Executor binding parameters must form a record")
        require_type(self.result)


class ToolExecutor(Protocol):
    bindings: tuple[ToolBinding, ...]

    def execute(self, tool_id: str, arguments: dict[str, object]) -> object: ...


def tool_data(tool: ToolDefinition) -> Value:
    return freeze(
        {
            "id": tool.id,
            "description": tool.description,
            "parameters": type_data(tool.parameters),
            "result": type_data(tool.result),
            "requires": expression_data(tool.contract.requires),
            "ensures": expression_data(tool.contract.ensures),
            "reads": tool.effects.reads,
            "writes": tool.effects.writes,
        }
    )
