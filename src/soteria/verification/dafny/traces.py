"""Typed symbolic traces with the same attempt/result boundary as runtime checks."""

from collections.abc import Mapping

from soteria.interfaces.policies import trace_schema
from soteria.interfaces.tools import ToolDefinition
from soteria.language.expressions import Field, Variable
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
        self.counts = {
            (log, tool): len(rows)
            for log in ("attempts", "results")
            for tool, rows in initial[log].items()
        }
        self.initialization = tuple(
            f"var {self.names[name]}: {encoder.type_name(typ)} := {encoder.value(initial[name], typ)};"
            for name, typ in self.schema.items()
        ) + (f"var {self.index}: int := {len(history)};",)

    def attempt(self, tool: str, args: str) -> tuple[str, ...]:
        self.counts["attempts", tool] += 1
        return (
            f"{self.index} := {self.index} + 1;",
            self._append("attempts", tool, {"args": args, "index": self.index}),
        )

    def result(self, tool: str, args: str, result: str) -> tuple[str, ...]:
        self.counts["results", tool] += 1
        return (
            self._append("results", tool, {"args": args, "index": self.index, "result": result}),
        )

    @property
    def sequence_lengths(self):
        return {Field(Variable(log), tool): size for (log, tool), size in self.counts.items()}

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
