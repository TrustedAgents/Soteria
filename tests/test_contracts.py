import pytest

from soteria.interfaces.tools import Effects, ToolContract, ToolDefinition, tool_data
from soteria.language.encoding import expression_data, expression_from_data
from soteria.language.expressions import Field, Operation, Operator, Variable, literal
from soteria.language.types import Primitive, RecordType
from soteria.language.values import dumps, fingerprint, freeze, loads


def positive_tool():
    return ToolDefinition(
        "sample.increment",
        RecordType((("n", Primitive.INT),)),
        Primitive.INT,
        ToolContract(
            Operation(Operator.GE, (Field(Variable("args"), "n"), literal(0))),
            Operation(Operator.GT, (Variable("result"), Field(Variable("args"), "n"))),
        ),
        Effects((), ()),
    )


def test_tool_contracts_validate_scope_and_types():
    assert positive_tool().id == "sample.increment"
    with pytest.raises(TypeError, match="Undeclared"):
        ToolDefinition(
            "sample.bad", RecordType(), Primitive.INT, ToolContract(requires=Variable("result"))
        )
    with pytest.raises(TypeError, match="boolean"):
        ToolDefinition("sample.bad", RecordType(), Primitive.INT, ToolContract(ensures=literal(1)))


def test_contract_expression_codec_preserves_meaning_and_identity():
    tool = positive_tool()
    for expr in (tool.contract.requires, tool.contract.ensures):
        assert expression_from_data(loads(dumps(expression_data(expr)))) == expr
    assert fingerprint(tool_data(tool)) == fingerprint(tool_data(positive_tool()))
    changed = ToolDefinition(tool.id, tool.parameters, tool.result, effects=Effects((), ()))
    assert fingerprint(tool_data(tool)) != fingerprint(tool_data(changed))


@pytest.mark.parametrize(
    "raw",
    [
        {"kind": "variable", "name": "x", "ignored": True},
        {"kind": "eval", "source": "1 + 2"},
        {"kind": "operation", "operator": "python_eval", "operands": []},
        {"kind": "operation", "operator": "eq", "operands": "x"},
    ],
)
def test_decoder_rejects_unknown_constructs_and_extra_fields(raw):
    with pytest.raises((TypeError, ValueError)):
        expression_from_data(freeze(raw))


def test_effects_do_not_retain_mutable_collections():
    writes = ["reservations"]
    effect = Effects([], writes)
    writes.clear()
    assert effect.writes == ("reservations",)
    assert Effects().writes == ("*",)


def test_namespaced_ids_are_required():
    with pytest.raises(ValueError, match="namespaced"):
        ToolDefinition("cancel", RecordType(), Primitive.UNIT)


def test_effect_group_is_not_silently_split_into_characters():
    with pytest.raises(TypeError, match="sequence"):
        Effects(reads="reservations")
