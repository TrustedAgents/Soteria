import pytest

from soteria.language.encoding import expression_data, expression_from_data
from soteria.language.expressions import (
    Field,
    Operation,
    Operator,
    Record,
    Variable,
    dependencies,
    evaluate,
    infer_type,
    literal,
)
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.language.values import freeze


def test_structured_arguments_are_typed_frozen_and_round_trip():
    fields = [("value", Variable("x")), ("empty", Record())]
    record = Record(fields)
    fields.clear()
    schema = {"x": Primitive.INT}
    assert infer_type(record, schema) == RecordType(
        (("value", Primitive.INT), ("empty", RecordType()))
    )
    assert evaluate(record, {"x": 7}, schema).value == freeze({"value": 7, "empty": {}})
    assert dependencies(record) == {"x"}
    assert expression_from_data(expression_data(record)) == record


def test_strict_record_construction_preserves_missing_evidence_and_errors():
    record = Record((("known", literal(1)), ("missing", Variable("x"))))
    result = evaluate(Field(record, "known"), {}, {"x": Primitive.INT})
    assert result.missing == {"x"}
    bad = Operation(Operator.AT, (literal((), SequenceType(Primitive.INT)), literal(0)))
    result = evaluate(Field(Record((("known", literal(1)), ("bad", bad))), "known"), {}, {})
    assert result.error
    with pytest.raises(ValueError, match="Duplicate"):
        Record((("x", literal(1)), ("x", literal(2))))


def test_sequence_construction_preserves_duplicate_occurrences():
    singleton = Operation(Operator.SINGLETON, (Variable("x"),))
    concatenated = Operation(Operator.CONCAT, (singleton, singleton))
    schema = {"x": Primitive.INT}
    assert infer_type(concatenated, schema) == SequenceType(Primitive.INT)
    assert evaluate(concatenated, {"x": 7}, schema).value == (7, 7)
    assert expression_from_data(expression_data(concatenated)) == concatenated
    incompatible = Operation(
        Operator.CONCAT, (singleton, literal((True,), SequenceType(Primitive.BOOL)))
    )
    assert evaluate(incompatible, {"x": 7}, schema).error
