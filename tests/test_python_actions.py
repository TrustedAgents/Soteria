import ast

import pytest
from test_decision_validation import SPEC
from test_iteration_compilation import TOOL
from test_iteration_validation import BODY

from soteria.language.expressions import Variable
from soteria.language.plans import Call, Decide, ForEach, Invoke
from soteria.language.python_actions import action, annotation
from soteria.language.python_expressions import PlanSyntaxError
from soteria.language.types import Primitive, RecordType, SequenceType


def parse(source):
    return action(
        ast.parse(source, mode="eval").body,
        tools={TOOL.id: TOOL},
        plans={BODY.id: BODY},
        decisions={SPEC.id: SPEC},
        bind="answer",
    )


def test_named_arguments_and_record_arguments_resolve_to_the_same_declared_call():
    named, result = parse("tool('batch.read', value=7)")
    record, _ = parse("tool('batch.read', {'value': 7})")
    assert named == record and isinstance(named, Call) and result == Primitive.INT
    assert isinstance(parse("invoke('batch.identity', value=7, position=0)")[0], Invoke)
    assert isinstance(parse("decide('app.select', minimum=3)")[0], Decide)


def test_iteration_binders_and_return_type_are_preserved():
    value, result = parse(
        "foreach('batch.identity', values, args={'value': element, 'position': i}, item='element', index='i', max_items=2)"
    )
    assert isinstance(value, ForEach)
    assert value.collection == Variable("values")
    assert value.item == "element" and value.index == "i" and value.max_items == 2
    assert result == SequenceType(Primitive.INT)


def test_annotation_names_resolve_only_against_host_declared_types():
    custom = RecordType((("number", Primitive.INT),))
    node = ast.parse("list[Contact]", mode="eval").body
    assert annotation(node, {"Contact": custom}) == SequenceType(custom)
    with pytest.raises(PlanSyntaxError):
        annotation(node, {})


@pytest.mark.parametrize(
    "source",
    [
        "tool(name, value=7)",
        "tool('missing.tool')",
        "tool('batch.read', *values)",
        "tool('batch.read', **values)",
        "tool('batch.read', {'value': 7}, value=8)",
        "foreach('batch.identity', values, max_items=True)",
        "foreach('batch.identity', values, max_items=-1)",
        "foreach('batch.identity', values, args={'value': 7, 'value': 8})",
        "foreach('batch.identity', values, wrong=7)",
    ],
)
def test_dynamic_action_syntax_and_invalid_bounds_are_rejected(source):
    with pytest.raises((PlanSyntaxError, ValueError)):
        parse(source)
