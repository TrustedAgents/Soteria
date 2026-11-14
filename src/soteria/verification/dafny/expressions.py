"""Translate typed expressions and their strict evaluation prerequisites."""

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
    infer_type,
    literal,
)
from soteria.language.substitution import substitute
from soteria.language.types import Primitive, RecordType, SequenceType, Type, conforms
from soteria.language.values import Value


class TranslationError(ValueError):
    pass


def conjunction(parts: tuple[str, ...] | list[str]) -> str:
    meaningful = tuple(dict.fromkeys(part for part in parts if part != "true"))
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


class ExpressionEncoder:
    """One translation unit; generated symbols never contain user identifiers.

    ``names`` are backend-owned Dafny expressions, not user-provided source text.
    Assert ``defined`` before using ``text``. Dafny's short-circuit boolean
    semantics must not hide an error that the concrete evaluator would report.
    """

    def __init__(self):
        self._records: dict[RecordType, str] = {}
        self._counter = 0
        self._counts = False

    @property
    def helper_symbols(self):
        return ("CountTrue",) if self._counts else ()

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
        if self._counts:
            lines.append(
                "function {:fuel 16} CountTrue(xs: seq<bool>): nat decreases |xs| "
                "{ if |xs| == 0 then 0 else (if xs[0] then 1 else 0) + CountTrue(xs[1..]) }"
            )
        return "\n".join(lines)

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
            return f"seq(0, (emptyIndex: int) => {self.default(typ.element)})"
        return self.construct(typ, {name: self.default(field) for name, field in typ.fields})

    def value(self, value: Value, typ: Type) -> str:
        if not conforms(value, typ):
            raise TranslationError("Literal does not match its declared type")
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
                return self.default(typ)
            return "[" + ", ".join(self.value(item, typ.element) for item in value) + "]"
        return self.construct(
            typ, {name: self.value(value[name], field) for name, field in typ.fields}
        )

    def encode(
        self,
        expr: Expr,
        schema: Mapping[str, Type],
        names: Mapping[str, str],
        *,
        sequence_lengths: Mapping[Expr, int] | None = None,
        availability: Mapping[str, str] | None = None,
    ) -> EncodedExpression:
        try:
            infer_type(expr, schema)
            self._terms = 0
            self._availability = availability or {}
            return self._encode(expr, schema, names, sequence_lengths or {})
        except (TypeError, KeyError) as exc:
            raise TranslationError(str(exc)) from exc

    def _encode(self, expr, schema, names, lengths) -> EncodedExpression:
        self._terms += 1
        if self._terms > 4096:
            raise TranslationError("Expression expansion limit exceeded")
        if isinstance(expr, Literal):
            return EncodedExpression(self.value(expr.value, expr.type))
        if isinstance(expr, Variable):
            return EncodedExpression(
                names[expr.name], available=self._availability.get(expr.name, "true")
            )
        if isinstance(expr, Field):
            record = self._encode(expr.record, schema, names, lengths)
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
            source = self._encode(expr.source, schema, names, lengths)
            if expr.source in lengths:
                size = lengths[expr.source]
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
                    for index in range(size)
                )
                universal = expr.kind == QuantifierKind.ALL
                relation = " && " if universal else " || "
                text = relation.join(f"({part.text})" for part in predicates) or (
                    "true" if universal else "false"
                )
                if expr.kind == QuantifierKind.COUNT:
                    text = (
                        " + ".join(f"(if {part.text} then 1 else 0)" for part in predicates) or "0"
                    )
                defined = conjunction(
                    [
                        source.defined,
                        implies(source.available, f"|{source.text}| == {size}"),
                        implies(
                            source.available, conjunction([part.defined for part in predicates])
                        ),
                    ]
                )
                available = conjunction([part.available for part in predicates])
                if expr.kind != QuantifierKind.COUNT and available != "true":
                    decisive = (
                        " || ".join(
                            f"(({part.available}) && ({'!' if universal else ''}({part.text})))"
                            for part in predicates
                        )
                        or "false"
                    )
                    available = f"({available}) || ({decisive})"
                if source.available != "true":
                    text = f"(if {source.available} then ({text}) else {self.default(infer_type(expr, schema))})"
                return EncodedExpression(text, defined, conjunction([source.available, available]))
            index = f"q{self._counter}"
            self._counter += 1
            predicate = self._encode(
                expr.predicate,
                {**schema, expr.variable: infer_type(expr.source, schema).element},
                {**names, expr.variable: f"({source.text})[{index}]"},
                lengths,
            )
            bounds = f"0 <= {index} < |{source.text}|"
            universal = expr.kind == QuantifierKind.ALL
            quantifier, relation = ("forall", "==>") if universal else ("exists", "&&")
            binder = f"{index}: int {{:trigger ({source.text})[{index}]}}"
            text = f"({quantifier} {binder} :: ({bounds}) {relation} ({predicate.text}))"
            predicate_defined = (
                "true"
                if predicate.defined == "true"
                else f"(forall {binder} :: ({bounds}) ==> ({predicate.defined}))"
            )
            predicate_available = (
                "true"
                if predicate.available == "true"
                else f"(forall {binder} :: ({bounds}) ==> ({predicate.available}))"
            )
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
            if expr.variable not in dependencies(expr.predicate):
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
            return EncodedExpression(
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
        if not isinstance(expr, Operation):
            raise TranslationError(f"Unsupported expression: {type(expr).__name__}")
        operands = tuple(self._encode(part, schema, names, lengths) for part in expr.operands)
        defined = [part.defined for part in operands]
        available = conjunction([part.available for part in operands])
        a = operands[0].text
        op = expr.operator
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
                    decisive = "!" if op == Operator.AND else ""
                    available = f"({available}) || " + " || ".join(
                        f"(({part.available}) && ({decisive}({part.text})))" for part in operands
                    )
        return EncodedExpression(text, conjunction(defined), available)
