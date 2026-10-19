from soteria.language.expressions import (
    Field,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Record,
    Variable,
    dependencies,
    evaluate,
    literal,
)
from soteria.language.substitution import names, substitute
from soteria.language.types import Primitive, SequenceType


def test_substitution_avoids_capturing_a_free_variable_in_a_replacement():
    expr = Quantifier(
        QuantifierKind.ALL,
        "x",
        literal((1, 2), SequenceType(Primitive.INT)),
        Operation(Operator.LT, (Variable("x"), Variable("limit"))),
    )
    result = substitute(expr, {"limit": Variable("x")}, avoid=frozenset(("_soteria_q_0",)))
    assert result.variable not in ("x", "_soteria_q_0")
    assert dependencies(result) == {"x"}
    assert evaluate(result, {"x": 3}, {"x": Primitive.INT}).is_true
    assert not evaluate(result, {"x": 1}, {"x": Primitive.INT}).is_true
    assert expr.variable == "x"


def test_simultaneous_substitution_does_not_rewrite_inserted_values_twice():
    result = substitute(
        Record((("x", Variable("x")), ("y", Variable("y")))), {"x": Variable("y"), "y": literal(7)}
    )
    assert result == Record((("x", Variable("y")), ("y", literal(7))))


def test_parameter_records_and_nested_scopes_preserve_lexical_meaning():
    inner = Quantifier(
        QuantifierKind.ANY,
        "item",
        Variable("items"),
        Operation(Operator.EQ, (Variable("item"), Field(Variable("args"), "wanted"))),
    )
    result = substitute(
        inner, {"args": Record((("wanted", Variable("item")),))}, avoid=frozenset(("item",))
    )
    schema = {"item": Primitive.INT, "items": SequenceType(Primitive.INT)}
    assert evaluate(result, {"item": 7, "items": (7, 8)}, schema).is_true
    assert not evaluate(result, {"item": 6, "items": (7, 8)}, schema).is_true
    assert {"item", "items"} < names(result)


def test_bound_variables_are_not_replaced_by_free_variable_substitution():
    expr = Quantifier(
        QuantifierKind.ALL,
        "x",
        literal((1,), SequenceType(Primitive.INT)),
        Operation(Operator.EQ, (Variable("x"), literal(1))),
    )
    assert substitute(expr, {"x": literal(2)}) == expr
