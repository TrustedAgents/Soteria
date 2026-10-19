from dataclasses import replace

import pytest

from soteria.language.encoding import expression_data, expression_from_data
from soteria.language.expressions import (
    Field,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Variable,
    dependencies,
    evaluate,
    literal,
)
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.language.values import dumps, freeze, loads


def exists(source, predicate):
    return Quantifier(QuantifierKind.ANY, "item", source, predicate)


def test_missing_existential_witness_is_false_not_skipped():
    source = literal([], SequenceType(Primitive.INT))
    expr = exists(source, literal(True))
    assert evaluate(expr, {}, {}).value is False
    assert evaluate(replace(expr, kind=QuantifierKind.ALL), {}, {}).is_true


def test_precedence_policy_requires_matching_earlier_observation():
    row = RecordType((("id", Primitive.INT), ("index", Primitive.INT)))
    schema = {"lookups": SequenceType(row), "cancellations": SequenceType(row)}
    same = Operation(
        Operator.EQ, (Field(Variable("lookup"), "id"), Field(Variable("cancel"), "id"))
    )
    before = Operation(
        Operator.LT, (Field(Variable("lookup"), "index"), Field(Variable("cancel"), "index"))
    )
    policy = Quantifier(
        QuantifierKind.ALL,
        "cancel",
        Variable("cancellations"),
        Quantifier(
            QuantifierKind.ANY,
            "lookup",
            Variable("lookups"),
            Operation(Operator.AND, (same, before)),
        ),
    )
    cancellation = [{"id": 7, "index": 2}]
    for lookups, valid in (
        ([], False),
        ([{"id": 8, "index": 1}], False),
        ([{"id": 7, "index": 3}], False),
        ([{"id": 7, "index": 1}], True),
    ):
        result = evaluate(
            policy, freeze({"lookups": lookups, "cancellations": cancellation}), schema
        )
        assert result.known
        assert result.value is valid
    assert dependencies(policy) == {"lookups", "cancellations"}
    assert expression_from_data(loads(dumps(expression_data(policy)))) == policy


def test_unknown_predicate_stays_unresolved_without_a_decisive_witness():
    expr = exists(literal([1], SequenceType(Primitive.INT)), Variable("flag"))
    result = evaluate(expr, {}, {"flag": Primitive.BOOL})
    assert result.missing == {"flag"}
    assert not result.is_true
    predicate = Operation(
        Operator.OR, (Variable("flag"), Operation(Operator.EQ, (Variable("item"), literal(2))))
    )
    expr = replace(expr, source=literal([1, 2], SequenceType(Primitive.INT)), predicate=predicate)
    assert evaluate(expr, {}, {"flag": Primitive.BOOL}).is_true


def test_type_and_scope_errors_are_explicit():
    assert evaluate(exists(literal(1), literal(True)), {}, {}).error
    assert evaluate(exists(literal([1], SequenceType(Primitive.INT)), literal(1)), {}, {}).error
    expr = exists(literal([1], SequenceType(Primitive.INT)), literal(True))
    assert evaluate(expr, {"item": 2}, {"item": Primitive.INT}).error
    with pytest.raises(TypeError):
        Quantifier("python_eval", "x", literal(None), literal(True))


def test_quantifier_does_not_mask_errors_after_a_witness():
    source = literal([0, 1], SequenceType(Primitive.INT))
    predicate = Operation(
        Operator.AT, (literal([True], SequenceType(Primitive.BOOL)), Variable("item"))
    )
    result = evaluate(exists(source, predicate), {}, {})
    assert result.error
    assert not result.is_true
