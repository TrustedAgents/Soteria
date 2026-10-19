import pytest

from soteria.language.expressions import evaluate
from soteria.language.python_expressions import PlanSyntaxError, parse_expression
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.language.values import freeze


def test_structured_and_quantified_expressions_are_translated_without_python_evaluation():
    schema = {"xs": SequenceType(Primitive.INT)}
    expression = parse_expression("{'first': xs[0], 'ok': all(0 <= x < 10 for x in xs)}", schema)
    result = evaluate(expression, {"xs": (3, 3)}, schema)
    assert result.value == freeze({"first": 3, "ok": True})
    assert parse_expression("[]", {}, expected=SequenceType(Primitive.INT)).value == ()
    expression = parse_expression(
        "{'items': []}", {}, expected=RecordType((("items", SequenceType(Primitive.INT)),))
    )
    assert evaluate(expression, {}, {}).value == freeze({"items": ()})


def test_boolean_expressions_keep_the_ir_strict_definedness_semantics():
    expression = parse_expression("False and xs[9] == 0", {"xs": SequenceType(Primitive.INT)})
    result = evaluate(expression, {"xs": (1,)}, {"xs": SequenceType(Primitive.INT)})
    assert result.error and not result.is_true


@pytest.mark.parametrize(
    "source",
    [
        "__import__('os').system('touch /tmp/soteria-must-not-run')",
        "(lambda: 1)()",
        "open('secret').read()",
        "x.__class__.__mro__",
        "[x for x in xs]",
        "all(x for x in xs if x)",
        "(x := 1)",
        "1.5",
        "1 / 2",
        "1 in [1]",
        "[]",
        "[1, True]",
        "{'x': 1, 'x': 2}",
        "concat(*xs)",
    ],
)
def test_unsupported_python_and_type_errors_are_explicit(source):
    with pytest.raises(PlanSyntaxError):
        parse_expression(source, {"xs": SequenceType(Primitive.INT)})


def test_syntax_and_size_failures_include_source_positions():
    with pytest.raises(PlanSyntaxError, match="Invalid Python syntax"):
        parse_expression("(", {})
    with pytest.raises(PlanSyntaxError, match="size limit"):
        parse_expression("1" * 100001, {})
    with pytest.raises(PlanSyntaxError, match="1:1"):
        parse_expression("missing", {})
