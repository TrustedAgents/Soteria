"""Typed symbolic traces with the same attempt/result boundary as runtime checks."""

from collections.abc import Mapping
from itertools import count

from soteria.interfaces.policies import trace_schema
from soteria.interfaces.tools import ToolDefinition
from soteria.language.expressions import (
    Field,
    Literal,
    Operation,
    Operator,
    Variable,
    dependencies,
    evaluate,
    literal,
)
from soteria.language.types import RecordType, SequenceType, conforms
from soteria.language.values import FrozenMap
from soteria.runtime.events import CallEvent
from soteria.runtime.trace import trace_bindings
from soteria.verification.dafny.expressions import ExpressionEncoder, TranslationError

LOGS = ("attempts", "results")


class _WholeLogs(Mapping):
    """Dafny text for a whole trace variable, built only when a formula needs it.

    Formulas normally read one tool's log, which resolves to that log's own
    variable or constant. Building the record of every log registers a datatype per
    tool, so it happens only for a formula that references the record itself.
    """

    def __init__(self, trace):
        self._trace = trace
        self._names = {name: f"trace_{name}" for name in trace.schema}

    def __getitem__(self, name):
        if name not in self._names:
            raise KeyError(name)
        return self._trace.whole(name)

    def __iter__(self):
        return iter(self._names)

    def __len__(self):
        return len(self._names)


class TraceEncoder:
    """One ``seq`` variable per log the plan may append to; every other log is constant.

    ``appended`` names the ``(log, tool)`` pairs a modeled path can append to. A log
    outside it holds exactly its recorded rows in every modeled state, so it is a
    constant and formulas over it fold during generation. ``None`` keeps every log
    symbolic. The task context is always a constant.
    """

    def __init__(
        self,
        encoder: ExpressionEncoder,
        tools: Mapping[str, ToolDefinition],
        task_type: RecordType,
        context: FrozenMap,
        history: tuple[CallEvent, ...] = (),
        *,
        fold_history: bool = True,
        inputs: Mapping[str, tuple[object, object]] | None = None,
        appended=None,
    ):
        if not conforms(context, task_type):
            raise TranslationError("Task context does not match its declared type")
        self.encoder = encoder
        self.schema = trace_schema(tools, task_type)
        self.index = "trace_index"
        initial = trace_bindings(tools, context, history)
        self._initial = initial
        self.row_types = {
            (log, tool): dict(self.schema[log].fields)[tool].element
            for log in LOGS
            for tool, _ in self.schema[log].fields
        }
        keys = tuple(self.row_types)
        self.dynamic = tuple(key for key in keys if appended is None or key in frozenset(appended))
        self.variables = {
            key: f"t{'a' if key[0] == 'attempts' else 'r'}{position}"
            for position, key in enumerate(keys)
            if key in self.dynamic
        }
        # Expression -> Dafny variable, consulted before ordinary field access.
        self.symbols = {
            Field(Variable(log), tool): name for (log, tool), name in self.variables.items()
        }
        self.names = _WholeLogs(self)
        self.nested_lengths = {}
        for name, value in initial.items():
            self.nested_lengths.update(sequence_lengths(Variable(name), value))
        self.counts = {
            (log, tool): len(rows) for log in LOGS for tool, rows in initial[log].items()
        }
        # Rows a log has on every modeled path into the current state. It is the
        # length where that is known, and the least of the incoming lengths after
        # a join of paths that appended different numbers of rows. Logs only grow
        # at the end, so every position below it holds a row on every path.
        self.floors = dict(self.counts)
        self.constants = {Variable("task"): Literal(initial["task"], self.schema["task"])}
        for key, typ in self.row_types.items():
            if key not in self.variables:
                log, tool = key
                self.constants[Field(Variable(log), tool)] = Literal(
                    initial[log][tool], SequenceType(typ)
                )
        # Recorded rows are concrete and logs are append-only, so row ``i`` of the
        # history denotes the same value in every modeled state. Folding them at
        # generation time spares the solver from re-deriving each one through
        # every later append.
        if fold_history:
            for (log, tool), typ in self.row_types.items():
                for position, row in enumerate(initial[log][tool]):
                    key = Operation(Operator.AT, (Field(Variable(log), tool), literal(position)))
                    self.constants[key] = Literal(row, typ)
        # Rows appended by the plan are partly fixed too: where every path into a
        # state agrees on a log's length and the global call index, an appended
        # row's position, index and literal arguments are known. The plan encoder
        # saves and restores this state around each branch (``snapshot`` and
        # ``restore``) and keeps what all incoming edges agree on at a join
        # (``join``). ``index_value`` is None where incoming edges disagree.
        # A log's version changes whenever a row is appended to it. Versions are
        # never reused, so equal versions mean the same rows, lengths and constants
        # even after the plan encoder backtracks to another branch.
        self._clock = count(1)
        self.versions = {key: 0 for key in self.counts}
        # Rule conjunct (by identity) -> (version, length) of its log when a
        # sub-plan exit last settled all of that log's rows on this path. The
        # length is None where it is unknown. Kept by the plan encoder.
        self.marks = {}
        # Log -> (version after its last segment, rows this plan appended since).
        # Those rows are known one by one although the log's length is not.
        self.tails = {}
        self.fold_history = fold_history
        self.fold_path_rows = True
        self.index_value = len(history)
        self._literal_arguments = {}
        # Plan inputs bound to exact values for this proof: name -> (value, type).
        # An argument computed only from them is as fixed as a literal one.
        inputs = inputs or {}
        self._input_values = {name: value for name, (value, _) in inputs.items()}
        self._input_types = {name: typ for name, (_, typ) in inputs.items()}
        # Set by the plan encoder in a program that appends sub-plan segments:
        # ``(key, variable, rows) -> lines`` to emit before ``variable`` grows by
        # ``rows`` (the append lemmas of the named predicates over that log).
        self.before_append = None
        self.initialization = tuple(
            f"var {name}: seq<{encoder.type_name(self.row_types[key])}> := "
            f"{encoder.value(initial[key[0]][key[1]], SequenceType(self.row_types[key]))};"
            for key, name in self.variables.items()
        ) + (f"var {self.index}: int := {len(history)};",)

    def whole(self, name):
        """The Dafny value of a whole trace variable, from per-log variables and constants."""
        typ = self.schema[name]
        if name not in LOGS:
            return self.encoder.value(self._initial[name], typ)
        fields = {}
        for tool, field_type in typ.fields:
            variable = self.variables.get((name, tool))
            fields[tool] = (
                variable
                if variable is not None
                else self.encoder.value(self._initial[name][tool], field_type)
            )
        return self.encoder.construct(typ, fields)

    def recorded(self, log, tool) -> int:
        """Rows of one log that come from the recorded history."""
        return len(self._initial[log][tool])

    def touch(self, keys=None):
        """Mark logs as changed; with no argument, every log."""
        for key in self.versions if keys is None else keys:
            self.versions[key] = next(self._clock)

    def snapshot(self):
        """The generation-time facts of the current point, to restore or join."""
        return (
            self.counts.copy(),
            self.nested_lengths.copy(),
            self.constants.copy(),
            self.versions.copy(),
            self.index_value,
            self.marks.copy(),
            self.tails.copy(),
            self.floors.copy(),
        )

    def restore(self, snapshot):
        counts, lengths, constants, versions, index, marks, tails, floors = snapshot
        self.counts, self.nested_lengths = counts.copy(), lengths.copy()
        self.constants, self.versions = constants.copy(), versions.copy()
        self.index_value = index
        self.marks, self.tails = marks.copy(), tails.copy()
        self.floors = floors.copy()

    def join(self, snapshots):
        """Keep the facts that hold on every incoming edge of a control join.

        The state after a join is the disjunction of its incoming states (paper
        §2.2), so a fact true on each of them holds after it. Everything else is
        left to the solver: unknown lengths keep quantifiers symbolic.
        """
        first, rest = snapshots[0], snapshots[1:]

        def agreed(position):
            return {
                key: value
                for key, value in first[position].items()
                if all(key in other[position] and other[position][key] == value for other in rest)
            }

        self.counts = {
            key: value if all(other[0][key] == value for other in rest) else None
            for key, value in first[0].items()
        }
        self.nested_lengths = agreed(1)
        self.constants = agreed(2)
        # A log every edge left at the same version holds the same rows on each.
        self.versions = {
            key: value if all(other[3][key] == value for other in rest) else next(self._clock)
            for key, value in first[3].items()
        }
        self.index_value = first[4] if all(other[4] == first[4] for other in rest) else None
        self.marks, self.tails = agreed(5), agreed(6)
        self.floors = {
            key: min(value, *(other[7][key] for other in rest)) if rest else value
            for key, value in first[7].items()
        }

    def version(self, dependencies):
        """Identity of everything a formula reading these ``(log, tool)`` pairs can see."""
        return tuple(
            tuple(sorted((key, value) for key, value in self.versions.items() if key[0] == log))
            if tool == "*"
            else self.versions[log, tool]
            for log, tool in sorted(dependencies)
        )

    def _require(self, log, tool):
        if (log, tool) not in self.variables:
            raise TranslationError(f"The trace model has no {log} log variable for {tool}")
        return self.variables[log, tool]

    def _fix_row(self, log, tool, position):
        """Record the generation-time facts about one row appended at a known position."""
        row = Operation(Operator.AT, (Field(Variable(log), tool), literal(position)))
        if self.index_value is not None:
            self.constants[Field(row, "index")] = literal(self.index_value)
        for name, known in self._literal_arguments.items():
            self.constants[Field(Field(row, "args"), name)] = known

    def attempt(self, tool: str, args: str, arguments=()) -> tuple[str, ...]:
        variable = self._require("attempts", tool)
        count = self.counts["attempts", tool]
        if self.index_value is not None:
            self.index_value += 1
        self.touch([("attempts", tool)])
        self._literal_arguments = {}
        if count is not None:
            row = Operation(
                Operator.AT,
                (Field(Variable("attempts"), tool), literal(count)),
            )
            parameters = dict(dict(self.row_types["attempts", tool].fields)["args"].fields)
            for binding in arguments:
                if dependencies(binding.value) <= self._input_values.keys():
                    value = evaluate(binding.value, self._input_values, self._input_types)
                    if not value.known:
                        continue
                    self.nested_lengths.update(
                        sequence_lengths(Field(Field(row, "args"), binding.name), value.value)
                    )
                    self._literal_arguments[binding.name] = Literal(
                        value.value, parameters[binding.name]
                    )
            if self.fold_history and self.fold_path_rows:
                self._fix_row("attempts", tool, count)
            self.counts["attempts", tool] += 1
            self.floors["attempts", tool] = count + 1
        return (
            f"{self.index} := {self.index} + 1;",
            *self._append(
                variable, ("attempts", tool), count, {"args": args, "index": self.index}
            ),
            *self._link(variable, ("attempts", tool), count, {"args": args, **self._index()}),
        )

    def result(self, tool: str, args: str, result: str) -> tuple[str, ...]:
        variable = self._require("results", tool)
        self.touch([("results", tool)])
        count = self.counts["results", tool]
        if count is not None:
            if self.fold_history and self.fold_path_rows:
                self._fix_row("results", tool, count)
            self.counts["results", tool] += 1
            self.floors["results", tool] = count + 1
        fields = {"args": args, "index": self.index, "result": result}
        return (
            *self._append(variable, ("results", tool), count, fields),
            *self._link(
                variable,
                ("results", tool),
                count,
                {"args": args, "result": result, **self._index()},
            ),
        )

    def _index(self):
        # A folded index is checked like the other folded fields.
        return {} if self.index_value is None else {"index": str(self.index_value)}

    def _link(self, variable, key, position, fields):
        """Assert that the row just appended holds the values the plan computed.

        Folding removes index comparisons and argument reads from later formulas.
        The solver used those terms to relate a row to the plan's own variables;
        these checked assertions state the relation directly. They are proved, not
        assumed, and only emitted where the row's position is known.
        """
        if not (self.fold_history and self.fold_path_rows) or position is None:
            return ()
        row_type = self.row_types[key]
        row = f"{variable}[{position}]"
        return tuple(
            f"assert {self.encoder.field(row, row_type, name)} == {value};"
            for name, value in fields.items()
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

    @property
    def sequence_floors(self):
        """Lower bounds on the logs whose length is unknown here (design D24)."""
        return {
            Field(Variable(log), tool): floor
            for (log, tool), floor in self.floors.items()
            if self.counts[log, tool] is None and floor > 0
        }

    def _append(self, variable, key, position, fields: Mapping[str, str]) -> tuple[str, ...]:
        row = self.encoder.construct(self.row_types[key], fields)
        append = f"{variable} := {variable} + [{row}];"
        # Where the row's position is unknown (after a join of paths of different
        # lengths, or after a segment), ``_link`` cannot name it. This checked
        # fact gives the solver the row as a term.
        last = f"assert ({variable})[|{variable}| - 1] == {row};"
        if self.before_append is None:
            return (append,) if position is not None else (append, last)
        lines = (*self.before_append(key, variable, f"[{row}]"), append)
        if position is None:
            lines += (last,)
            if key in self.tails:
                base, rows = self.tails[key]
                self.tails[key] = base, rows + 1
        return lines

    def segment_view(self, segments: Mapping[tuple[str, str], str]):
        """Constants and symbols under which a formula reads only ``segments``.

        ``segments`` maps ``(log, tool)`` to the variable holding the rows one
        sub-plan exit adds to that log. Every other log is empty in this view.
        """
        constants = {Variable("task"): self.constants[Variable("task")]}
        symbols = {}
        for (log, tool), typ in self.row_types.items():
            if (log, tool) in segments:
                symbols[Field(Variable(log), tool)] = segments[log, tool]
            else:
                constants[Field(Variable(log), tool)] = Literal((), SequenceType(typ))
        return constants, symbols

    def extend(self, keys, *, advanced: bool) -> None:
        """Record that a sub-plan exit appended unknown rows to the logs ``keys``.

        Those logs lose their known lengths. ``advanced`` says that the exit may
        have made calls, so the call index is no longer known either. Rows already
        at known positions keep them: logs only grow at the end.
        """
        for key in keys:
            self._require(*key)
            self.counts[key] = None
        self.touch(list(keys))
        for key in keys:
            self.tails[key] = self.versions[key], 0
        if advanced:
            self.index_value = None
        self._literal_arguments = {}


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
