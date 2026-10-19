"""Policy requirements for checked argument construction from tool results."""

from dataclasses import dataclass

from soteria.language.expressions import Operator
from soteria.language.names import require_id
from soteria.language.types import Primitive, RecordType, SequenceType


def path_type(typ, path):
    for part in path:
        if type(part) is str and isinstance(typ, RecordType) and part in dict(typ.fields):
            typ = dict(typ.fields)[part]
        elif type(part) is int and part >= 0 and isinstance(typ, SequenceType):
            typ = typ.element
        elif type(part) is int and part >= 0 and typ == Primitive.STRING:
            pass
        else:
            raise ValueError("Provenance path is incompatible with its declared schema")
    return typ


@dataclass(frozen=True, slots=True)
class ArgumentSource:
    """Require at least one declared source, with only allowed scalar transformations.

    This certifies checked data flow, not exclusive dependence or mathematical
    sensitivity (for example, multiplication by zero still has an input).
    """

    tool: str
    argument_path: tuple[str | int, ...]
    source_tool: str
    result_path: tuple[str | int, ...] = ()
    transformations: tuple[Operator, ...] = ()
    fresh: bool = True

    def __post_init__(self):
        require_id(self.tool)
        require_id(self.source_tool)
        for attr in ("argument_path", "result_path"):
            path = tuple(getattr(self, attr))
            if any(type(p) not in (str, int) or type(p) is int and p < 0 for p in path):
                raise ValueError("Provenance paths require fields and nonnegative indices")
            object.__setattr__(self, attr, path)
        ops = tuple(self.transformations)
        if any(not isinstance(op, Operator) for op in ops):
            raise TypeError("Transformations must be declared operators")
        object.__setattr__(
            self, "transformations", tuple(sorted(set(ops), key=lambda op: op.value))
        )
        if type(self.fresh) is not bool:
            raise TypeError("Freshness requirement must be boolean")

    def validate(self, tools):
        if self.tool not in tools or self.source_tool not in tools:
            raise ValueError("Provenance requirement names an unregistered tool")
        target = path_type(tools[self.tool].parameters, self.argument_path)
        source = path_type(tools[self.source_tool].result, self.result_path)
        if not self.transformations and target != source:
            raise TypeError("Direct provenance requires matching source and argument types")

    def to_data(self):
        return {
            "tool": self.tool,
            "argument_path": self.argument_path,
            "source_tool": self.source_tool,
            "result_path": self.result_path,
            "transformations": tuple(op.value for op in self.transformations),
            "fresh": self.fresh,
        }
