"""Typed symbolic traces with the same attempt/result boundary as runtime checks."""

from collections.abc import Mapping

from soteria.interfaces.policies import trace_schema
from soteria.interfaces.tools import ToolDefinition
from soteria.language.expressions import (
    Field,
    Operation,
    Operator,
    Variable,
    dependencies,
    evaluate,
    literal,
)
from soteria.language.types import RecordType, conforms
from soteria.language.values import FrozenMap
from soteria.runtime.events import CallEvent
from soteria.runtime.trace import trace_bindings
from soteria.verification.dafny.expressions import ExpressionEncoder, TranslationError


class TraceEncoder:
    def __init__(
        self,
        encoder: ExpressionEncoder,
        tools: Mapping[str, ToolDefinition],
        task_type: RecordType,
        context: FrozenMap,
        history: tuple[CallEvent, ...] = (),
    ):
        if not conforms(context, task_type):
            raise TranslationError("Task context does not match its declared type")
        self.encoder = encoder
        self.schema = trace_schema(tools, task_type)
        self.names = {name: f"trace_{name}" for name in self.schema}
        self.index = "trace_index"
        initial = trace_bindings(tools, context, history)
        self.nested_lengths = {}
        for name, value in initial.items():
            self.nested_lengths.update(sequence_lengths(Variable(name), value))
        self.counts = {
            (log, tool): len(rows)
            for log in ("attempts", "results")
            for tool, rows in initial[log].items()
        }
        self.initialization = tuple(
            f"var {self.names[name]}: {encoder.type_name(typ)} := {encoder.value(initial[name], typ)};"
            for name, typ in self.schema.items()
        ) + (f"var {self.index}: int := {len(history)};",)

    def attempt(self, tool: str, args: str, arguments=()) -> tuple[str, ...]:
        count = self.counts["attempts", tool]
        if count is not None:
            row = Operation(
                Operator.AT,
                (Field(Variable("attempts"), tool), literal(count)),
            )
            for binding in arguments:
                if not dependencies(binding.value):
                    value = evaluate(binding.value, {}, {})
                    if not value.known:
                        continue
                    self.nested_lengths.update(
                        sequence_lengths(Field(Field(row, "args"), binding.name), value.value)
                    )
            self.counts["attempts", tool] += 1
        return (
            f"{self.index} := {self.index} + 1;",
            self._append("attempts", tool, {"args": args, "index": self.index}),
        )

    def result(self, tool: str, args: str, result: str) -> tuple[str, ...]:
        if self.counts["results", tool] is not None:
            self.counts["results", tool] += 1
        return (
            self._append("results", tool, {"args": args, "index": self.index, "result": result}),
        )

    @property
    def sequence_lengths(self):
        logs = {Field(Variable(log), tool) for log, tool in self.counts}
        return {
            **{expr: size for expr, size in self.nested_lengths.items() if expr not in logs},
            **{
                Field(Variable(log), tool): size
                for (log, tool), size in self.counts.items()
                if size is not None
            },
        }

    def _append(self, log: str, tool: str, fields: Mapping[str, str]) -> str:
        typ = self.schema[log]
        variable = self.names[log]
        row_type = dict(typ.fields)[tool].element
        row = self.encoder.construct(row_type, fields)
        updated = {
            name: self.encoder.field(variable, typ, name) + (f" + [{row}]" if name == tool else "")
            for name, _ in typ.fields
        }
        return f"{variable} := {self.encoder.construct(typ, updated)};"


def sequence_lengths(expr, value):
    """Shape hints only; the encoder proves each length before expanding it."""
    result = {}
    if isinstance(value, FrozenMap):
        for name, child in value.items():
            result.update(sequence_lengths(Field(expr, name), child))
    elif isinstance(value, tuple):
        result[expr] = len(value)
        for index, child in enumerate(value):
            result.update(sequence_lengths(Operation(Operator.AT, (expr, literal(index))), child))
    return result
