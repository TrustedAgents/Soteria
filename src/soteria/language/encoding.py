"""Canonical expression encoding used by fingerprints and persisted artifacts."""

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
    require_expr,
)
from soteria.language.types import type_data, type_from_data
from soteria.language.values import FrozenMap, Value, freeze

LANGUAGE_VERSION = "7"


def expression_data(expr: Expr) -> Value:
    require_expr(expr)
    if isinstance(expr, Literal):
        return freeze({"kind": "literal", "type": type_data(expr.type), "value": expr.value})
    if isinstance(expr, Variable):
        return freeze({"kind": "variable", "name": expr.name})
    if isinstance(expr, Field):
        return freeze({"kind": "field", "record": expression_data(expr.record), "name": expr.name})
    if isinstance(expr, Record):
        return freeze(
            {
                "kind": "record",
                "fields": {name: expression_data(value) for name, value in expr.fields},
            }
        )
    if isinstance(expr, Quantifier):
        return freeze(
            {
                "kind": "quantifier",
                "quantifier": expr.kind.value,
                "variable": expr.variable,
                "source": expression_data(expr.source),
                "predicate": expression_data(expr.predicate),
            }
        )
    return freeze(
        {
            "kind": "operation",
            "operator": expr.operator.value,
            "operands": tuple(expression_data(item) for item in expr.operands),
        }
    )


def expression_from_data(value: Value) -> Expr:
    if not isinstance(value, FrozenMap):
        raise ValueError("Expression must be a record")
    kind = value.get("kind")
    if kind == "literal" and set(value) == {"kind", "type", "value"}:
        return Literal(value["value"], type_from_data(value["type"]))
    if kind == "variable" and set(value) == {"kind", "name"}:
        return Variable(value["name"])
    if kind == "field" and set(value) == {"kind", "record", "name"}:
        return Field(expression_from_data(value["record"]), value["name"])
    if (
        kind == "record"
        and set(value) == {"kind", "fields"}
        and isinstance(value["fields"], FrozenMap)
    ):
        return Record(
            tuple((name, expression_from_data(expr)) for name, expr in value["fields"].items())
        )
    if kind == "quantifier" and set(value) == {
        "kind",
        "quantifier",
        "variable",
        "source",
        "predicate",
    }:
        return Quantifier(
            QuantifierKind(value["quantifier"]),
            value["variable"],
            expression_from_data(value["source"]),
            expression_from_data(value["predicate"]),
        )
    if kind == "operation" and set(value) == {"kind", "operator", "operands"}:
        if type(value["operands"]) is not tuple:
            raise ValueError("Operands must be a sequence")
        return Operation(
            Operator(value["operator"]),
            tuple(expression_from_data(item) for item in value["operands"]),
        )
    raise ValueError(f"Invalid or unsupported expression encoding: {kind!r}")
