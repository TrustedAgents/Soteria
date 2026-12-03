"""Translate typed expressions and their strict evaluation prerequisites."""

import re
from collections.abc import Mapping
from dataclasses import dataclass

from soteria.language.expressions import (
    Expr,
    Field,
    Literal,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Record,
    Variable,
    dependencies,
    evaluate,
    infer_type,
    literal,
)
from soteria.language.substitution import substitute
from soteria.language.types import Primitive, RecordType, SequenceType, Type, conforms
from soteria.language.values import FrozenMap, Value


class TranslationError(ValueError):
    pass


_RECORD = re.compile(r"\bR\d+\b")
_NAMED = re.compile(r"\bAny(\d+)(?:Grows)?\b")
_COUNTED = re.compile(r"\bCount(\d+)\(")
COUNT_TRUE = (
    "function {:fuel 16} CountTrue(xs: seq<bool>): nat decreases |xs| "
    "{ if |xs| == 0 then 0 else (if xs[0] then 1 else 0) + CountTrue(xs[1..]) }"
)
# A quantifier written out by this encoder; its bound index is ``q<number>``.
_BINDER = re.compile(r"\b(?:forall|exists) q\d+: int\b")
# ``Term(x)`` is true. It names ``x`` as a term of the formula it stands in.
TERM = "predicate Term<T>(x: T) { true }"
# In ``skip``: every instance of the quantifier is established by the caller.
SETTLED = object()


@dataclass(frozen=True, slots=True)
class Tail:
    """In ``skip``, for a sequence of unknown length: the rows left to check.

    The instances before position ``base`` (a backend expression) are established
    by the caller, and exactly ``rows`` rows follow it. They are then checked one
    by one, like the rows of a sequence of known length, instead of through a
    quantifier the solver would have to instantiate.
    """

    base: str
    rows: int


_SOURCE = "_soteria_source"
_HOLE = "_soteria_hole_"
APPEND_ROWS = (
    "lemma AppendRows<T>(a: seq<T>, b: seq<T>)\n"
    "  ensures forall i: int {:trigger (a + b)[i]} :: 0 <= i < |a + b| ==> "
    "(a + b)[i] == if i < |a| then a[i] else b[i - |a|]\n"
    "{}"
)
TERM_LIMIT = 4096  # Symbolic terms emitted for one expression.
VISIT_LIMIT = 262144  # Terms visited for one expression, including folded ones.


def _bare(text: str) -> str:
    """Drop parentheses that enclose the whole text, so equal conditions compare equal."""
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        for position, character in enumerate(text):
            depth += (character == "(") - (character == ")")
            if depth == 0 and position < len(text) - 1:
                return text  # The first parenthesis closes before the end.
        text = text[1:-1]
    return text


def conjunction(parts: tuple[str, ...] | list[str]) -> str:
    meaningful = tuple(dict.fromkeys(_bare(part) for part in parts if part != "true"))
    return " && ".join(f"({part})" for part in meaningful) or "true"


def implies(condition, consequence):
    if condition == "true" or consequence == "true":
        return consequence
    return f"({condition}) ==> ({consequence})"


@dataclass(frozen=True, slots=True)
class EncodedExpression:
    text: str
    defined: str = "true"
    available: str = "true"
    # The value whenever ``defined`` holds, when it is fixed at generation time.
    # It simplifies ``text`` only; ``defined`` always keeps every operand's
    # prerequisites, so folding cannot hide a strict-evaluation error.
    constant: Literal | None = None
    # For an ``and``/``or`` whose value may be unknown: the operator and the
    # operands of the whole chain of that operator. An enclosing operation of the
    # same kind states its availability over these, not over ``available``.
    chain: tuple | None = None


def _result_type(operator: Operator, first: Type) -> Type:
    """Type of a well-typed operation, from its operator and first operand type."""
    if operator in (Operator.ADD, Operator.SUB, Operator.MUL, Operator.LENGTH):
        return Primitive.INT
    if operator == Operator.AT:
        return first.element
    if operator == Operator.SINGLETON:
        return SequenceType(first)
    if operator == Operator.CONCAT:
        return first
    return Primitive.BOOL


def _unabsorbed(parts):
    """Operands whose decisive term is not absorbed in a three-valued availability.

    The availability of a Boolean combination is ``A || (a1 && d1) || ...`` with
    ``A`` the conjunction of the operands' availabilities ``ai``. When every
    operand that has a condition has the same one, ``A`` is that condition and
    absorbs each ``ai && di`` that repeats it: ``X || (X && d)`` is ``X``.
    """
    conditions = {_bare(part.available) for part in parts} - {"true"}
    if len(conditions) != 1:
        return tuple(parts)
    return tuple(part for part in parts if part.available == "true")


def _chain_availability(parts, conjunctive: bool) -> str:
    """When ``p1 and ... and pn`` (or the same with ``or``) has a known value.

    Three-valued: every operand is known, or one that is known decides the
    result. This is what the pairwise rule gives for a nested chain once
    ``A || (A && B)`` is reduced to ``A``; written per pair, the condition of the
    left operand appears twice at each level and the text doubles per operand.
    """
    available = conjunction([part.available for part in parts])
    decisive = "!" if conjunctive else ""
    terms = [
        f"(({part.available}) && ({decisive}({part.text})))" for part in _unabsorbed(parts)
    ]
    return " || ".join([f"({available})", *terms]) if terms else available


def _decided(parts, absorbing: bool):
    """Simplify a Boolean combination whose operands are all available.

    Returns ``(constant, remaining)``: a decided truth value, or the operands
    that still determine the result. Constants equal to the identity are dropped.
    """
    remaining = []
    for part in parts:
        if part.constant is None:
            remaining.append(part)
        elif part.constant.value is absorbing:
            return absorbing, ()
    return (None, tuple(remaining)) if remaining else (not absorbing, ())


@dataclass(frozen=True, slots=True)
class _NamedPredicate:
    """``any(P(x) for x in s)`` as a Dafny predicate over ``s`` and the values ``P`` uses.

    ``key`` is the quantifier with its values left open. It fixes the definition
    and the append lemma up to the names of generated symbols, so a lemma proved
    for one key holds wherever that key appears again.
    """

    name: str
    element: Type
    key: tuple
    definition: str
    statement: str  # The append lemma's name, parameters and postcondition.
    proof: str

    def lemma(self, proved: bool) -> str:
        if proved:
            return f"lemma {{:axiom}} {self.statement}"
        return f"lemma {self.statement}\n{self.proof}"


class ExpressionEncoder:
    """One translation unit; generated symbols never contain user identifiers.

    ``names`` are backend-owned Dafny expressions, not user-provided source text.
    Assert ``defined`` before using ``text``. Dafny's short-circuit boolean
    semantics must not hide an error that the concrete evaluator would report.

    ``named_predicates`` is for programs that append a sequence of unknown rows to
    a log (a certified sub-plan's segment). Dafny's solver instantiates a
    quantifier only at terms it already has, so ``exists c :: ... log[c] ...``
    written out is lost when ``log`` becomes ``log + seg``. Each ``any`` over a log
    of unknown length is then a predicate ``AnyN(log, values...)``, with a lemma
    ``AnyNGrows`` stating that it stays true when rows are appended. The predicate
    is defined as exactly the quantifier it replaces, and the lemma is proved by
    the verifier, so naming changes what the solver finds, never what holds.
    """

    def __init__(self, *, named_predicates: bool = False):
        self._records: dict[RecordType, str] = {}
        self._counter = 0
        self._counts = False
        self._empty = False
        self._term_predicate = False
        # Template -> (name, definition) of a named count, or None if it is partial.
        self._count_functions: dict[tuple, tuple[str, str] | None] = {}
        self._literal_text: dict[tuple[int, int], tuple] = {}
        self._symbols: Mapping[Expr, str] = {}
        self._skip: Mapping[int, int] = {}
        self._floors: Mapping[Expr, int] = {}
        # Template -> predicate, or None when the template cannot be named.
        self._named: dict[tuple, _NamedPredicate | None] | None = (
            {} if named_predicates else None
        )
        # Keys of the predicates whose append lemma the trusted verifier has
        # already proved. Their lemmas are stated without a proof.
        self.proved_lemmas: frozenset = frozenset()
        # Parameters of the predicate being defined that stand for logs.
        self._log_parameters: frozenset = frozenset()

    @property
    def helper_symbols(self):
        counts = tuple(entry[0] for entry in self._count_functions.values() if entry)
        return (("CountTrue",) if self._counts else ()) + counts

    def type_name(self, typ: Type) -> str:
        if isinstance(typ, Primitive):
            return {
                Primitive.BOOL: "bool",
                Primitive.INT: "int",
                Primitive.STRING: "string",
                Primitive.UNIT: "Unit",
            }[typ]
        if isinstance(typ, SequenceType):
            return f"seq<{self.type_name(typ.element)}>"
        if isinstance(typ, RecordType):
            if typ not in self._records:
                for _, field_type in typ.fields:
                    self.type_name(field_type)
                self._records[typ] = f"R{len(self._records)}"
            return self._records[typ]
        raise TranslationError(f"Unsupported type: {typ!r}")

    @property
    def declarations(self) -> str:
        lines = ["datatype Unit = Unit"]
        for typ, name in self._records.items():
            fields = ", ".join(
                f"f{i}: {self.type_name(field)}" for i, (_, field) in enumerate(typ.fields)
            )
            lines.append(f"datatype {name} = {name}({fields})")
        if self._empty:
            lines.append("function Empty<T>(): seq<T> { [] }")
        if self._term_predicate:
            lines.append(TERM)
        if self._counts:
            lines.append(COUNT_TRUE)
        lines += [entry[1] for entry in self._count_functions.values() if entry]
        return "\n".join(lines)

    def declarations_for(self, text: str, *, named: bool = True) -> str:
        """Declarations the given program text needs, in dependency order.

        Constant folding renders literals whose text is then dropped, which
        registers record types that nothing references. Dafny translates every
        declared datatype, so only those reachable from ``text`` are emitted.
        """
        # Named counts and predicates may use each other, so close over both.
        wanted, counts, named = named, "", ""
        while True:
            more_counts = self.count_declarations(text + "\n" + named)
            more_named = self.named_declarations(text + "\n" + more_counts) if wanted else ""
            if (more_counts, more_named) == (counts, named):
                break
            counts, named = more_counts, more_named
        text = "\n".join(filter(None, (text, named, counts)))
        by_name = {name: typ for typ, name in self._records.items()}
        used, pending = set(), [name for name in _RECORD.findall(text) if name in by_name]
        while pending:
            name = pending.pop()
            if name not in used:
                used.add(name)
                for _, field in by_name[name].fields:
                    pending.extend(_RECORD.findall(self.type_name(field)))
        lines = ["datatype Unit = Unit"]
        for typ, name in self._records.items():
            if name in used:
                fields = ", ".join(
                    f"f{i}: {self.type_name(field)}" for i, (_, field) in enumerate(typ.fields)
                )
                lines.append(f"datatype {name} = {name}({fields})")
        if "Empty<" in text:
            lines.append("function Empty<T>(): seq<T> { [] }")
        if "Term(" in text:
            lines.append(TERM)
        if "CountTrue(" in text:
            lines.append(COUNT_TRUE)
        if counts:
            lines.append(counts)
        if named:
            lines.append(named)
        return "\n".join(lines)

    def count_functions(self, text: str) -> tuple[tuple[str, str], ...]:
        """Named counts the text uses, with those their definitions use."""
        entries = {int(entry[0][5:]): entry for entry in self._count_functions.values() if entry}
        used, pending = set(), [int(number) for number in _COUNTED.findall(text)]
        while pending:
            number = pending.pop()
            if number in entries and number not in used:
                used.add(number)
                pending.extend(int(n) for n in _COUNTED.findall(entries[number][1]))
        return tuple(entries[number] for number in sorted(used))

    def count_declarations(self, text: str) -> str:
        return "\n".join(definition for _, definition in self.count_functions(text))

    def helper_symbols_for(self, text: str) -> tuple[str, ...]:
        text = "\n".join((text, self.named_declarations(text)))
        counts = self.count_functions(text)
        text = "\n".join((text, *(definition for _, definition in counts)))
        symbols = ("CountTrue",) if "CountTrue(" in text else ()
        symbols += tuple(name for name, _ in counts)
        for entry in self.named_predicates(text):
            symbols += (entry.name,)
            if entry.key not in self.proved_lemmas:
                symbols += (entry.name + "Grows",)
        if "AppendRows(" in text:
            symbols += ("AppendRows",)
        return symbols

    def named_predicates(self, text: str) -> tuple[_NamedPredicate, ...]:
        """Named predicates the text uses, with those their definitions use."""
        if not self._named:
            return ()
        entries = {
            int(entry.name[3:]): entry for entry in self._named.values() if entry is not None
        }
        used, pending = set(), [int(number) for number in _NAMED.findall(text)]
        while pending:
            number = pending.pop()
            if number in entries and number not in used:
                used.add(number)
                pending.extend(int(n) for n in _NAMED.findall(entries[number].definition))
        return tuple(entries[number] for number in sorted(used))

    def named_declarations(self, text: str) -> str:
        """Predicates and append lemmas ``text`` needs, and ``AppendRows`` if it is called."""
        parts = []
        for entry in self.named_predicates(text):
            parts += [entry.definition, entry.lemma(entry.key in self.proved_lemmas)]
        if "AppendRows(" in text:
            parts.append(APPEND_ROWS)
        return "\n".join(parts)

    def lemma_library(self, text: str):
        """A program that proves the append lemmas ``text`` needs and are not yet proved.

        Returns ``(source, symbols, keys)``, or None when there is nothing to
        prove. The program holds every predicate the lemmas mention and no plan.
        """
        entries = self.named_predicates(text)
        pending = [entry for entry in entries if entry.key not in self.proved_lemmas]
        if not pending:
            return None
        parts = [entry.definition for entry in entries] + [entry.lemma(False) for entry in pending]
        body = "\n".join(parts)
        source = self.declarations_for(body, named=False) + "\n" + body + "\n"
        symbols = tuple(entry.name for entry in entries) + tuple(
            entry.name + "Grows" for entry in pending
        )
        # A definition may count; the helpers it uses are checked with it.
        counts = self.count_functions(body)
        if counts or "CountTrue(" in body:
            symbols += ("CountTrue", *(name for name, _ in counts))
        return source, symbols, tuple(entry.key for entry in pending)

    def _known(self, known: Literal) -> str:
        """Literal text for a folded constant; each record is rendered once.

        Frozen records keep their identity when a literal wraps them, so identity
        is a stable key. Sequences are copied by freezing and are rendered directly.
        """
        if not isinstance(known.value, FrozenMap):
            return self.value(known.value, known.type)
        key = id(known.value), id(known.type)
        cached = self._literal_text.get(key)
        if cached is None:
            # Retain the objects so their identities cannot be reused by other values.
            cached = known.value, known.type, self.value(known.value, known.type)
            self._literal_text[key] = cached
        return cached[2]

    def construct(self, typ: RecordType, fields: Mapping[str, str]) -> str:
        if set(fields) != {name for name, _ in typ.fields}:
            raise TranslationError("Record constructor fields do not match the schema")
        return f"{self.type_name(typ)}({', '.join(fields[name] for name, _ in typ.fields)})"

    def field(self, record: str, typ: RecordType, name: str) -> str:
        self.type_name(typ)
        for i, (field, _) in enumerate(typ.fields):
            if field == name:
                return f"({record}).f{i}"
        raise TranslationError(f"Unknown record field: {name}")

    def default(self, typ: Type) -> str:
        if isinstance(typ, Primitive):
            return {
                Primitive.BOOL: "false",
                Primitive.INT: "0",
                Primitive.STRING: '""',
                Primitive.UNIT: "Unit",
            }[typ]
        if isinstance(typ, SequenceType):
            # The empty literal denotes the same value as seq(0, lambda), and its
            # translation is far cheaper: record defaults nest one lambda per field.
            return "[]"
        return self.construct(typ, {name: self.default(field) for name, field in typ.fields})

    def value(self, value: Value, typ: Type) -> str:
        if not conforms(value, typ):
            raise TranslationError("Literal does not match its declared type")
        return self._value(value, typ, False)

    def _value(self, value: Value, typ: Type, nested: bool) -> str:
        """Literal text; ``nested`` values are typed by their enclosing literal."""
        if typ == Primitive.UNIT:
            return "Unit"
        if typ == Primitive.BOOL:
            return "true" if value else "false"
        if typ == Primitive.INT:
            return f"({value})"
        if typ == Primitive.STRING:
            escaped = []
            for char in value:
                point = ord(char)
                if 0xD800 <= point <= 0xDFFF:
                    raise TranslationError("Dafny strings cannot contain Unicode surrogates")
                if char in ('"', "\\"):
                    escaped.append("\\" + char)
                elif 32 <= point < 127:
                    escaped.append(char)
                else:
                    escaped.append(f"\\U{{{point:X}}}")
            return '"' + "".join(escaped) + '"'
        if isinstance(typ, SequenceType):
            if not value:
                # A bare [] has no element type where nothing else fixes it, as in
                # |[]|; the generic helper states it without a lambda.
                return self.default(typ) if nested else self.empty(typ)
            # Elements are typed only if the whole literal is, so they keep ``nested``.
            return "[" + ", ".join(self._value(item, typ.element, nested) for item in value) + "]"
        return self.construct(
            typ, {name: self._value(value[name], field, True) for name, field in typ.fields}
        )

    def empty(self, typ: SequenceType) -> str:
        self._empty = True
        return f"Empty<{self.type_name(typ.element)}>()"

    def encode(
        self,
        expr: Expr,
        schema: Mapping[str, Type],
        names: Mapping[str, str],
        *,
        sequence_lengths: Mapping[Expr, int] | None = None,
        availability: Mapping[str, str] | None = None,
        constants: Mapping[Expr, Literal] | None = None,
        symbols: Mapping[Expr, str] | None = None,
        skip: Mapping[int, int] | None = None,
        floors: Mapping[Expr, int] | None = None,
    ) -> EncodedExpression:
        """``constants`` maps subexpressions to values fixed in every modeled state.

        The caller guarantees them; the trace encoder supplies rows of the recorded
        history, which append-only logs never change. ``symbols`` maps
        subexpressions to the backend variables that hold them, such as one trace
        log, so the enclosing record is never built. ``skip`` maps a universal
        quantifier node (by identity) to a number of leading instances the caller
        has already established; they are left out of the encoding. The number
        may be a pair ``(count, text)``: ``count`` where the sequence's length is
        known, ``text`` (a backend expression) where it is not. ``SETTLED`` means
        every instance is established. ``floors`` maps a sequence of unknown
        length to a number of rows it is known to have; a quantifier over it is
        written as those rows one by one and a quantifier over the rest.
        """
        try:
            infer_type(expr, schema)
            self._terms = self._visits = 0
            self._availability = availability or {}
            self._constants = constants or {}
            self._symbols = symbols or {}
            self._skip = skip or {}
            self._floors = floors or {}
            self._log_parameters = frozenset()
            # Names a quantifier could rebind, hiding the constants that mention them.
            self._constant_roots = frozenset().union(
                *(dependencies(key) for key in self._constants)
            )
            return self._encode(expr, schema, names, sequence_lengths or {})
        except (TypeError, KeyError) as exc:
            raise TranslationError(str(exc)) from exc

    def _apply_named(self, expr, source, schema, names, lengths):
        """``any(P(x) for x in log)`` as an application of its named predicate, or None.

        The predicate's parameters are the log and, in order, every largest part of
        ``P`` that does not depend on a variable bound inside the quantifier. Those
        parts are passed by value (``n.index``, not ``n`` and its log), so the same
        predicate serves the full log, a segment, and every outer row.

        Returns None where the quantifier must be written out as before: its body
        can be undefined, or a part depends on a value that may be stale.
        """
        if source.defined != "true" or source.available != "true":
            return None
        element = infer_type(expr.source, schema).element
        holes: list[tuple[Expr, Type, bool]] = []

        def close(node, bound):
            if isinstance(node, Literal):
                return node
            if not dependencies(node) & bound:
                is_log = node in self._log_parameters or (
                    isinstance(node, Field)
                    and isinstance(node.record, Variable)
                    and node.record.name in ("attempts", "results")
                )
                holes.append((node, infer_type(node, schema), is_log))
                return Variable(f"{_HOLE}{len(holes) - 1}")
            if isinstance(node, Variable):
                return node
            if isinstance(node, Field):
                return Field(close(node.record, bound), node.name)
            if isinstance(node, Record):
                return Record(tuple((name, close(value, bound)) for name, value in node.fields))
            if isinstance(node, Quantifier):
                return Quantifier(
                    node.kind,
                    node.variable,
                    close(node.source, bound),
                    close(node.predicate, bound | {node.variable}),
                )
            return Operation(node.operator, tuple(close(item, bound) for item in node.operands))

        predicate = close(expr.predicate, frozenset((expr.variable,)))
        key = (
            expr.variable,
            predicate,
            element,
            tuple((typ, is_log) for _, typ, is_log in holes),
        )
        if key not in self._named:
            self._named[key] = None  # Reserved while the body is encoded.
            self._named[key] = self._define(key, len(self._named) - 1)
        entry = self._named[key]
        if entry is None:
            return None
        arguments, defined = [source.text], []
        for node, _, _ in holes:
            encoded = self._encode(node, schema, names, lengths)
            if encoded.available != "true":
                return None
            arguments.append(encoded.text)
            defined.append(encoded.defined)
        text, defined = f"{entry.name}({', '.join(arguments)})", conjunction(defined)
        if defined == "true":
            return EncodedExpression(text)
        # The quantifier evaluates these parts once per element, so not at all for
        # an empty log. Here they are arguments: read only for a nonempty log, and
        # required to be defined then.
        return EncodedExpression(
            f"(|{source.text}| > 0) && ({text})", f"(|{source.text}| <= 0) || ({defined})"
        )

    def _apply_count(self, expr, source, schema, names, lengths):
        """``count(P(x) for x in s)`` over a sequence of unknown length, as a named function.

        Written out, the count is ``CountTrue(seq(|s|, i => P(s[i])))``, and the
        solver does not see that two such terms are the same count: a guard that
        states a count over a list of unknown length did not prove the same count
        in a rule. ``CountN(s, values...)`` is defined as exactly that term, with
        every largest part of ``P`` that does not depend on a bound variable passed
        by value. Equal arguments then give equal counts by congruence, and the
        definition still unfolds where the solver knows the list. Bound variables
        are renamed in the template, so their names do not matter.

        Returns None where the count must be written out: its body can be
        undefined for some element.
        """
        element = infer_type(expr.source, schema).element
        holes: list[tuple[Expr, Type]] = []

        def close(node, bound):
            if isinstance(node, Literal):
                return node
            if not dependencies(node) & bound.keys():
                holes.append((node, infer_type(node, schema)))
                return Variable(f"{_HOLE}{len(holes) - 1}")
            if isinstance(node, Variable):
                return Variable(bound[node.name])
            if isinstance(node, Field):
                return Field(close(node.record, bound), node.name)
            if isinstance(node, Record):
                return Record(tuple((name, close(value, bound)) for name, value in node.fields))
            if isinstance(node, Quantifier):
                inner = {**bound, node.variable: f"_soteria_bound_{len(bound)}"}
                return Quantifier(
                    node.kind,
                    inner[node.variable],
                    close(node.source, bound),
                    close(node.predicate, inner),
                )
            return Operation(node.operator, tuple(close(item, bound) for item in node.operands))

        variable = "_soteria_bound_0"
        predicate = close(expr.predicate, {expr.variable: variable})
        key = (variable, predicate, element, tuple(typ for _, typ in holes))
        if key not in self._count_functions:
            self._count_functions[key] = None  # Reserved while the body is encoded.
            self._count_functions[key] = self._define_count(key, len(self._count_functions) - 1)
        entry = self._count_functions[key]
        if entry is None:
            return None
        arguments, defined, available = [source.text], [], []
        for node, _ in holes:
            encoded = self._encode(node, schema, names, lengths)
            arguments.append(encoded.text)
            defined.append(encoded.defined)
            available.append(encoded.available)
        self._counts = True
        text = f"{entry[0]}({', '.join(arguments)})"
        defined, available = conjunction(defined), conjunction(available)
        # The count reads these values once per element, so not at all for an
        # empty sequence. As arguments they are needed only for a nonempty one.
        empty = f"|{source.text}| <= 0"
        if source.available != "true":
            text = f"(if {source.available} then {text} else 0)"
        return EncodedExpression(
            text,
            conjunction(
                [
                    source.defined,
                    "true"
                    if defined == "true"
                    else implies(source.available, f"({empty}) || ({defined})"),
                ]
            ),
            conjunction(
                [source.available, "true" if available == "true" else f"({empty}) || ({available})"]
            ),
        )

    def _define_count(self, key, number) -> tuple[str, str] | None:
        """The named function of one count template, or None if its body is partial."""
        variable, predicate, element, holes = key
        name = f"Count{number}"
        schema = {_SOURCE: SequenceType(element), variable: element}
        schema.update({f"{_HOLE}{i}": typ for i, typ in enumerate(holes)})
        names = {_SOURCE: "s", variable: "(s)[w]"}
        names.update({f"{_HOLE}{i}": f"h{i}" for i in range(len(holes))})
        saved = (
            self._constants,
            self._symbols,
            self._availability,
            self._skip,
            self._constant_roots,
            self._log_parameters,
            self._floors,
        )
        self._constants, self._symbols, self._availability, self._skip = {}, {}, {}, {}
        self._constant_roots, self._log_parameters, self._floors = frozenset(), frozenset(), {}
        try:
            body = self._encode(predicate, schema, names, {})
        finally:
            (
                self._constants,
                self._symbols,
                self._availability,
                self._skip,
                self._constant_roots,
                self._log_parameters,
                self._floors,
            ) = saved
        if body.defined != "true" or body.available != "true":
            return None
        parameters = [f"s: {self.type_name(SequenceType(element))}"]
        parameters += [f"h{i}: {self.type_name(typ)}" for i, typ in enumerate(holes)]
        return name, (
            f"function {name}({', '.join(parameters)}): int\n{{\n"
            f"  CountTrue(seq(|s|, (w: int) requires 0 <= w < |s| => ({body.text})))\n}}"
        )

    def _define(self, key, number) -> _NamedPredicate | None:
        """The predicate and append lemma of one template, or None if it is partial."""
        variable, predicate, element, holes = key
        name = f"Any{number}"
        row_type = self.type_name(SequenceType(element))
        schema = {_SOURCE: SequenceType(element)}
        schema.update({f"{_HOLE}{i}": typ for i, (typ, _) in enumerate(holes)})
        parameters = [f"h{i}: {self.type_name(typ)}" for i, (typ, _) in enumerate(holes)]
        values = ", ".join(f"h{i}" for i in range(len(holes)))
        saved = (
            self._constants,
            self._symbols,
            self._availability,
            self._skip,
            self._constant_roots,
            self._log_parameters,
            self._floors,
        )
        self._constants, self._symbols, self._availability, self._skip = {}, {}, {}, {}
        self._floors = {}
        self._constant_roots = frozenset()
        self._log_parameters = frozenset(
            Variable(f"{_HOLE}{i}") for i, (_, is_log) in enumerate(holes) if is_log
        )

        def body(rows):
            """``P`` for the row at position ``w`` of ``rows``; None if it can be undefined."""
            names = {_SOURCE: rows, **{f"{_HOLE}{i}": f"h{i}" for i in range(len(holes))}}
            encoded = self._encode(
                predicate,
                {**schema, variable: element},
                {**names, variable: f"({rows})[w]"},
                {},
            )
            if encoded.defined != "true" or encoded.available != "true":
                return None
            return f"(0 <= w < |{rows}|) && ({encoded.text})"

        try:
            bodies = [body(rows) for rows in ("s", "a", "b")]
        finally:
            (
                self._constants,
                self._symbols,
                self._availability,
                self._skip,
                self._constant_roots,
                self._log_parameters,
                self._floors,
            ) = saved
        if None in bodies:
            return None
        whole, first, second = bodies

        def apply(rows):
            return f"{name}({', '.join(filter(None, (rows, values)))})"

        before, after, both = apply("a"), apply("b"), apply("a + b")
        # A witness among the appended rows, or else among the earlier ones.
        witness = (
            f"if {after} {{\n"
            f"      var w: int :| {second};\n"
            f"      assert (a + b)[|a| + w] == (b)[w];\n"
            f"    }} else if {before} {{\n"
            f"      var w: int :| {first};\n"
            f"      assert (a + b)[w] == (a)[w];\n"
            f"    }}"
        )
        grows = f"{before} || {after} ==> {both}"
        if holes:
            binders = ", ".join(parameters)
            ensures = f"forall {binders} {{:trigger {both}}} :: {grows}"
            proof = (
                f"  forall {binders} | {before} || {after}\n"
                f"    ensures {both}\n"
                f"  {{\n    {witness}\n  }}"
            )
        else:
            ensures, proof = grows, f"    {witness}"
        return _NamedPredicate(
            name,
            element,
            key,
            f"predicate {name}({', '.join([f's: {row_type}', *parameters])})\n"
            f"{{\n  exists w: int {{:trigger (s)[w]}} :: {whole}\n}}",
            f"{name}Grows(a: {row_type}, b: {row_type})\n  ensures {ensures}",
            f"{{\n{proof}\n}}",
        )

    def _settled(self, expr, symbolic=False):
        """Leading instances of a universal quantifier the caller established.

        An integer where the sequence is enumerated; with ``symbolic``, the lower
        bound to write in a quantifier over a sequence of unknown length.
        """
        if expr.kind != QuantifierKind.ALL:
            return 0
        settled = self._skip.get(id(expr), 0)
        if isinstance(settled, Tail):
            return settled.base
        if isinstance(settled, tuple):
            return settled[1] if symbolic else settled[0]
        return settled

    def _encode(self, expr, schema, names, lengths) -> EncodedExpression:
        # The term limit bounds what the verifier receives; terms folded to a
        # constant emit nothing. The visit limit separately bounds generation work.
        self._visits += 1
        if self._visits > VISIT_LIMIT:
            raise TranslationError("Expression expansion work limit exceeded")
        before = self._terms
        encoded = self._encode_term(expr, schema, names, lengths)
        if encoded.constant is None:
            self._terms += 1
            if self._terms > TERM_LIMIT:
                raise TranslationError("Expression expansion limit exceeded")
        else:
            # The operands of a term that folded are not part of its text.
            self._terms = before
        return encoded

    def _encode_term(self, expr, schema, names, lengths) -> EncodedExpression:
        if isinstance(expr, Literal):
            return EncodedExpression(self.value(expr.value, expr.type), constant=expr)
        # Supplied constants are exact plan inputs, recorded rows, and fields of
        # rows; other shapes skip the lookup.
        if (
            self._constants
            and (
                isinstance(expr, (Field, Variable))
                or isinstance(expr, Operation)
                and expr.operator == Operator.AT
                and isinstance(expr.operands[1], Literal)
            )
            and expr in self._constants
        ):
            known = self._constants[expr]
            return EncodedExpression(self._known(known), constant=known)
        if self._symbols and isinstance(expr, Field) and expr in self._symbols:
            return EncodedExpression(self._symbols[expr])
        if isinstance(expr, Variable):
            return EncodedExpression(
                names[expr.name], available=self._availability.get(expr.name, "true")
            )
        if isinstance(expr, Field):
            record = self._encode(expr.record, schema, names, lengths)
            if record.constant is not None and record.available == "true":
                field_type = dict(record.constant.type.fields)[expr.name]
                known = Literal(record.constant.value[expr.name], field_type)
                return EncodedExpression(self._known(known), record.defined, constant=known)
            return EncodedExpression(
                self.field(record.text, infer_type(expr.record, schema), expr.name),
                record.defined,
                record.available,
            )
        if isinstance(expr, Record):
            fields = {
                name: self._encode(value, schema, names, lengths) for name, value in expr.fields
            }
            return EncodedExpression(
                self.construct(
                    infer_type(expr, schema), {name: value.text for name, value in fields.items()}
                ),
                conjunction([value.defined for value in fields.values()]),
                conjunction([value.available for value in fields.values()]),
            )
        if isinstance(expr, Quantifier):
            if self._skip and self._skip.get(id(expr)) is SETTLED:
                return EncodedExpression("true", constant=Literal(True, Primitive.BOOL))
            source = self._encode(expr.source, schema, names, lengths)
            # A source fixed at generation time has a known length as well, so its
            # instances can be enumerated instead of left to quantifier triggers.
            fixed_source = source.constant is not None and source.available == "true"
            if expr.source in lengths or fixed_source:
                size = (
                    lengths[expr.source] if expr.source in lengths else len(source.constant.value)
                )
                if type(size) is not int or size < 0 or size > 4096:
                    raise TranslationError("Invalid or excessive finite quantifier expansion")
                predicates = tuple(
                    self._encode(
                        substitute(
                            expr.predicate,
                            {expr.variable: Operation(Operator.AT, (expr.source, literal(index)))},
                        ),
                        schema,
                        names,
                        lengths,
                    )
                    for index in range(min(self._settled(expr), size), size)
                )
                universal = expr.kind == QuantifierKind.ALL
                relation = " && " if universal else " || "
                foldable = source.available == "true" and all(
                    part.available == "true" for part in predicates
                )
                constant = None
                if expr.kind == QuantifierKind.COUNT:
                    fixed = sum(
                        part.constant.value for part in predicates if part.constant is not None
                    )
                    terms = [
                        f"(if {part.text} then 1 else 0)"
                        for part in predicates
                        if not foldable or part.constant is None
                    ]
                    if foldable and fixed:
                        terms.append(f"({fixed})")
                    text = " + ".join(terms) or "0"
                    if foldable and all(part.constant is not None for part in predicates):
                        constant = Literal(fixed, Primitive.INT)
                else:
                    terms = predicates
                    if foldable:
                        decided, terms = _decided(predicates, not universal)
                        if decided is not None:
                            constant = Literal(decided, Primitive.BOOL)
                    text = (
                        self.value(constant.value, Primitive.BOOL)
                        if constant is not None
                        else relation.join(f"({part.text})" for part in terms)
                        or ("true" if universal else "false")
                    )
                defined = conjunction(
                    [
                        source.defined,
                        # A fixed source is emitted as a literal of exactly this
                        # length; only a symbolic source needs the length checked.
                        "true"
                        if fixed_source
                        else implies(source.available, f"|{source.text}| == {size}"),
                        implies(
                            source.available, conjunction([part.defined for part in predicates])
                        ),
                    ]
                )
                available = conjunction([part.available for part in predicates])
                if expr.kind != QuantifierKind.COUNT and available != "true":
                    decisive = " || ".join(
                        f"(({part.available}) && ({'!' if universal else ''}({part.text})))"
                        for part in _unabsorbed(predicates)
                    )
                    if decisive:
                        available = f"({available}) || ({decisive})"
                if source.available != "true":
                    text = f"(if {source.available} then ({text}) else {self.default(infer_type(expr, schema))})"
                return EncodedExpression(
                    text, defined, conjunction([source.available, available]), constant
                )
            if (
                self._named is not None
                and expr.kind == QuantifierKind.ANY
                and (expr.source in self._symbols or expr.source in self._log_parameters)
                and expr.variable in dependencies(expr.predicate)
            ):
                named = self._apply_named(expr, source, schema, names, lengths)
                if named is not None:
                    return named

            if expr.kind == QuantifierKind.COUNT and expr.variable in dependencies(
                expr.predicate
            ):
                counted = self._apply_count(expr, source, schema, names, lengths)
                if counted is not None:
                    return counted

            def instance(position):
                """The predicate for the element at ``position`` of the source."""
                outer, outer_symbols = self._constants, self._symbols
                if expr.variable in self._constant_roots:
                    # The bound variable hides a constant of the same name in the body.
                    self._constants = {
                        key: value
                        for key, value in outer.items()
                        if expr.variable not in dependencies(key)
                    }
                if any(expr.variable in dependencies(key) for key in outer_symbols):
                    self._symbols = {
                        key: value
                        for key, value in outer_symbols.items()
                        if expr.variable not in dependencies(key)
                    }
                try:
                    return self._encode(
                        expr.predicate,
                        {**schema, expr.variable: infer_type(expr.source, schema).element},
                        {**names, expr.variable: f"({source.text})[{position}]"},
                        lengths,
                    )
                finally:
                    self._constants, self._symbols = outer, outer_symbols

            tail = self._skip.get(id(expr)) if self._skip else None
            if isinstance(tail, Tail) and expr.kind == QuantifierKind.ALL:
                rows = tuple(instance(f"{tail.base} + {offset}") for offset in range(tail.rows))
                if source.available == "true" and all(row.available == "true" for row in rows):
                    return EncodedExpression(
                        " && ".join(f"({row.text})" for row in rows) or "true",
                        conjunction(
                            [
                                source.defined,
                                f"|{source.text}| == {tail.base} + {tail.rows}",
                                *(row.defined for row in rows),
                            ]
                        ),
                    )
            dependent = expr.variable in dependencies(expr.predicate)
            universal = expr.kind == QuantifierKind.ALL
            # Rows the sequence is known to have although its length is not, such
            # as a log after a join of paths that appended different numbers of
            # rows. They are written out like the rows of a sequence of known
            # length, which gives the solver each instance instead of leaving it
            # to find the row. The quantifier then starts after them.
            start, head = self._settled(expr, True), ()
            floor = self._floors.get(expr.source) if self._floors else None
            if (
                floor is not None
                and type(start) is int
                and floor > start
                and dependent
                and expr.kind != QuantifierKind.COUNT
                and source.available == "true"
            ):
                rows = tuple(
                    self._encode(
                        substitute(
                            expr.predicate,
                            {expr.variable: Operation(Operator.AT, (expr.source, literal(position)))},
                        ),
                        schema,
                        names,
                        lengths,
                    )
                    for position in range(start, floor)
                )
                if all(row.available == "true" for row in rows):
                    start, head = floor, rows

            def whole(rest):
                """The quantifier's value: the rows written out, and ``rest`` for the others."""
                if not head:
                    return rest
                defined = conjunction(
                    [
                        source.defined,
                        f"|{source.text}| >= {floor}",
                        *(row.defined for row in head),
                        rest.defined,
                    ]
                )
                decided, remaining = _decided(head, not universal)
                if decided is (not universal):
                    # One written-out row settles the value whatever the rest holds.
                    return EncodedExpression(
                        self.value(decided, Primitive.BOOL),
                        defined,
                        rest.available,
                        Literal(decided, Primitive.BOOL),
                    )
                relation = " && " if universal else " || "
                text = relation.join([*(f"({row.text})" for row in remaining), f"({rest.text})"])
                return EncodedExpression(f"({text})", defined, rest.available)

            index = f"q{self._counter}"
            self._counter += 1
            predicate = instance(index)
            bounds = f"{start} <= {index} < |{source.text}|"
            quantifier, relation = ("forall", "==>") if universal else ("exists", "&&")
            binder = f"{index}: int {{:trigger ({source.text})[{index}]}}"

            def ranged(body):
                """The quantifier's range, naming the element where ``body`` hides it.

                The solver instantiates a quantified fact only at terms it has, and
                it does not look for terms inside a nested quantifier. An element
                that occurs only there is invisible: ``forall i :: R ==> exists j
                :: P(s[i], t[j])`` is then not provable even from itself. ``Term``
                is true, so stating it in the range changes no value. It is in the
                range, not the body, because Dafny splits a conjunction in the
                body into separate quantifiers and the term would be lost again.
                """
                if not _BINDER.search(body):
                    return f"({bounds})"
                self._term_predicate = True
                return f"({bounds}) && Term(({source.text})[{index}])"

            text = ""
            if dependent and expr.kind != QuantifierKind.COUNT:
                text = f"({quantifier} {binder} :: {ranged(predicate.text)} {relation} ({predicate.text}))"
            if dependent and expr.kind == QuantifierKind.ANY:
                # "Some element" needs a candidate, and the solver has none for a
                # sequence it knows only as nonempty. The first element is offered
                # as a term; the antecedent is true, so the value is unchanged.
                self._term_predicate = True
                first = f"(|{source.text}| > {start}) ==> Term(({source.text})[{start}])"
                text = f"(({first}) ==> {text})"
            # A condition that does not mention the element holds for every element
            # exactly when there is none or it holds: (forall i :: B ==> C) is
            # (|s| <= k) || C. This keeps nested conditions from repeating bodies.
            empty = f"|{source.text}| <= {start}"
            uniform = re.compile(rf"\b{index}\b")

            def every(condition):
                if condition == "true":
                    return "true"
                if not uniform.search(condition):
                    return f"({empty}) || ({condition})"
                return f"(forall {binder} :: {ranged(condition)} ==> ({condition}))"

            predicate_defined = every(predicate.defined)
            predicate_available = every(predicate.available)
            if expr.kind == QuantifierKind.COUNT:
                self._counts = True
                text = f"CountTrue(seq(|{source.text}|, ({index}: int) requires {bounds} => ({predicate.text})))"
                if source.available != "true":
                    text = f"(if {source.available} then ({text}) else 0)"
                return EncodedExpression(
                    text,
                    conjunction([source.defined, implies(source.available, predicate_defined)]),
                    conjunction([source.available, predicate_available]),
                )
            if not dependent:
                relation = "==>" if universal else "&&"
                text = f"(|{source.text}| > 0) {relation} ({predicate.text})"
                predicate_defined = f"(|{source.text}| > 0) ==> ({predicate.defined})"
            defined = conjunction(
                [
                    source.defined,
                    implies(source.available, predicate_defined),
                ]
            )
            decisive = f"(exists {binder} :: ({bounds}) && ({predicate.available}) && ({'!' if universal else ''}({predicate.text})))"
            if source.available != "true":
                text = f"(if {source.available} then ({text}) else {self.default(infer_type(expr, schema))})"
            if _bare(predicate.available) == _bare(source.available):
                # With S the source's availability, S && ((forall i :: S) || d) is S.
                return whole(EncodedExpression(text, defined, source.available))
            if predicate.available != "true" and not uniform.search(predicate.available):
                # With C independent of the element, the decisive term d implies C,
                # so ((|s| <= k) || C) || d is (|s| <= k) || C.
                return whole(
                    EncodedExpression(
                        text, defined, conjunction([source.available, predicate_available])
                    )
                )
            return whole(
                EncodedExpression(
                    text,
                    defined,
                    conjunction(
                        [
                            source.available,
                            "true"
                            if predicate_available == "true"
                            else f"({predicate_available}) || ({decisive})",
                        ]
                    ),
                )
            )
        if not isinstance(expr, Operation):
            raise TranslationError(f"Unsupported expression: {type(expr).__name__}")
        operands = tuple(self._encode(part, schema, names, lengths) for part in expr.operands)
        defined = [part.defined for part in operands]
        available = conjunction([part.available for part in operands])
        a = operands[0].text
        op = expr.operator
        if available == "true" and all(part.constant is not None for part in operands):
            # An error (such as an index out of range) is not folded: the ordinary
            # encoding below then states the prerequisite the verifier must prove.
            folded = evaluate(Operation(op, tuple(part.constant for part in operands)), {}, {})
            if folded.known:
                known = Literal(folded.value, _result_type(op, operands[0].constant.type))
                return EncodedExpression(self._known(known), conjunction(defined), constant=known)
        if available == "true" and op in (Operator.AND, Operator.OR):
            decided, remaining = _decided(operands, op == Operator.OR)
            if decided is not None:
                return EncodedExpression(
                    self.value(decided, Primitive.BOOL),
                    conjunction(defined),
                    constant=Literal(decided, Primitive.BOOL),
                )
            if len(remaining) == 1:
                return EncodedExpression(remaining[0].text, conjunction(defined))
        if op == Operator.NOT:
            text = f"!({a})"
        elif op == Operator.LENGTH:
            text = f"|{a}|"
        elif op == Operator.SINGLETON:
            text = f"[{a}]"
        else:
            b = operands[1].text
            if op == Operator.AT:
                defined.append(implies(available, f"0 <= ({b}) < |{a}|"))
                # Unknown operands are not evaluated by the concrete operator.
                # Keep their symbolic placeholder total even when an enclosing
                # three-valued Boolean expression has a known result.
                text = (
                    f"({a})[{b}]"
                    if available == "true"
                    else f"(if 0 <= ({b}) < |{a}| then ({a})[{b}] else {self.default(infer_type(expr, schema))})"
                )
            else:
                symbol = {
                    Operator.AND: "&&",
                    Operator.OR: "||",
                    Operator.EQ: "==",
                    Operator.NE: "!=",
                    Operator.LT: "<",
                    Operator.LE: "<=",
                    Operator.GT: ">",
                    Operator.GE: ">=",
                    Operator.ADD: "+",
                    Operator.SUB: "-",
                    Operator.MUL: "*",
                    Operator.CONCAT: "+",
                }[op]
                text = f"({a}) {symbol} ({b})"
                if op in (Operator.AND, Operator.OR) and available != "true":
                    # ``a and b and c`` arrives as nested pairs: take the chain's
                    # operands from an operand that is the same kind of chain.
                    parts = tuple(
                        leaf
                        for part in operands
                        for leaf in (part.chain[1] if part.chain and part.chain[0] == op else [part])
                    )
                    return EncodedExpression(
                        text,
                        conjunction(defined),
                        _chain_availability(parts, op == Operator.AND),
                        chain=(op, parts),
                    )
        return EncodedExpression(text, conjunction(defined), available)
