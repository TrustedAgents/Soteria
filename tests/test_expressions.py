import itertools

import pytest

from soteria.language.expressions import (
    Field,
    Operation,
    Operator,
    Variable,
    dependencies,
    evaluate,
    infer_type,
    literal,
)
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.language.values import freeze


def op(name, *operands):
    return Operation(name, operands)


@pytest.mark.parametrize("left,right", itertools.product((True, False, None), repeat=2))
def test_three_valued_boolean_logic(left, right):
    bindings = {k: v for k, v in (("a", left), ("b", right)) if v is not None}
    schema = {"a": Primitive.BOOL, "b": Primitive.BOOL}
    a, b = Variable("a"), Variable("b")
    and_result = evaluate(op(Operator.AND, a, b), bindings, schema)
    or_result = evaluate(op(Operator.OR, a, b), bindings, schema)
    expected_and = False if False in (left, right) else None if None in (left, right) else True
    expected_or = True if True in (left, right) else None if None in (left, right) else False
    for result, expected in ((and_result, expected_and), (or_result, expected_or)):
        assert result.error is None
        assert result.known == (expected is not None)
        if result.known:
            assert result.value is expected


def test_unit_value_is_distinct_from_missing():
    expr = Variable("unit")
    assert evaluate(expr, {"unit": None}, {"unit": Primitive.UNIT}).known
    result = evaluate(expr, {}, {"unit": Primitive.UNIT})
    assert not result.known
    assert result.missing == {"unit"}
    assert not result.is_true
    with pytest.raises(TypeError, match="explicitly"):
        bool(result)


def test_nested_access_and_dependencies():
    schema = {"row": RecordType((("ids", SequenceType(Primitive.INT)),))}
    expr = op(Operator.AT, Field(Variable("row"), "ids"), literal(1))
    assert infer_type(expr, schema) == Primitive.INT
    assert dependencies(expr) == {"row"}
    assert evaluate(expr, freeze({"row": {"ids": [4, 7]}}), schema).value == 7


@pytest.mark.parametrize("index", [-1, 1])
def test_indices_never_use_python_negative_indexing(index):
    expr = op(Operator.AT, literal([9], SequenceType(Primitive.INT)), literal(index))
    result = evaluate(expr, {}, {})
    assert not result.known
    assert "out of bounds" in result.error


def test_errors_are_not_hidden_by_boolean_operands():
    bad = op(
        Operator.EQ,
        op(Operator.AT, literal([], SequenceType(Primitive.INT)), literal(0)),
        literal(1),
    )
    for expr in (op(Operator.AND, literal(False), bad), op(Operator.OR, literal(True), bad)):
        result = evaluate(expr, {}, {})
        assert result.error
        assert not result.is_true


def test_no_implicit_bool_integer_coercion():
    expr = op(Operator.EQ, literal(True), literal(1))
    assert evaluate(expr, {}, {}).error
    result = evaluate(Variable("id"), {"id": True}, {"id": Primitive.INT})
    assert result.error


def test_unknown_constructs_and_undeclared_names_are_errors():
    with pytest.raises(TypeError):
        Operation("python_eval", ())
    assert evaluate(Variable("absent"), {}, {}).error
    assert evaluate(object(), {}, {}).error


def test_all_integer_operators():
    expected = {
        Operator.ADD: 10,
        Operator.SUB: 4,
        Operator.MUL: 21,
        Operator.LT: False,
        Operator.LE: False,
        Operator.GT: True,
        Operator.GE: True,
        Operator.EQ: False,
        Operator.NE: True,
    }
    for operator, value in expected.items():
        result = evaluate(op(operator, literal(7), literal(3)), {}, {})
        assert result.known
        assert result.value == value
    assert evaluate(op(Operator.NOT, literal(False)), {}, {}).is_true
    assert (
        evaluate(op(Operator.LENGTH, literal([1, 2], SequenceType(Primitive.INT))), {}, {}).value
        == 2
    )


def test_operand_list_is_frozen():
    operands = [literal(1), literal(2)]
    expr = Operation(Operator.ADD, operands)
    operands[1] = literal(10)
    assert evaluate(expr, {}, {}).value == 3


def test_literals_have_typed_structural_identity():
    assert literal(1) == literal(1)
    assert literal(True) != literal(1)
    assert len({literal(True), literal(1)}) == 2


def test_bad_arity_and_field_types_are_rejected():
    with pytest.raises(ValueError, match="requires 2"):
        Operation(Operator.ADD, (literal(1),))
    assert evaluate(Field(literal(1), "id"), {}, {}).error
