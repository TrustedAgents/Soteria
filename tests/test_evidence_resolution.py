from dataclasses import replace

import pytest

from soteria import Effects, ToolContract, ToolDefinition
from soteria.authoring import Field, Operation, Operator, Primitive, RecordType, Variable, literal
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.evidence import EvidenceError, resolve_evidence
from soteria.runtime.provenance import EvidenceExpression, ResultReference

READ = ToolDefinition(
    "app.read",
    RecordType(),
    RecordType((("count", Primitive.INT),)),
    effects=Effects(reads=("items",), writes=()),
)
WRITE = ToolDefinition(
    "app.write", RecordType(), Primitive.UNIT, effects=Effects(writes=("items",))
)
TOOLS = {tool.id: tool for tool in (READ, WRITE)}
EVENT = CallEvent(
    1, CallRequest("read", READ.id, {}), ToolOutcome(OutcomeStatus.SUCCESS, {"count": 7})
)


def test_field_computation_materializes_from_checked_history():
    recipe = EvidenceExpression(
        Operation(Operator.ADD, (Variable("n"), literal(3))),
        (("n", ResultReference("read", ("count",))),),
    )
    resolved = resolve_evidence(recipe, TOOLS, (EVENT,))
    assert resolved.value == 10 and resolved.type == Primitive.INT
    assert resolved.sources == (ResultReference("read", ("count",)),)
    assert not resolve_evidence(EvidenceExpression.from_value(10, Primitive.INT), TOOLS, ()).sources


@pytest.mark.parametrize(
    "status", [OutcomeStatus.SUCCESS, OutcomeStatus.FAILED, OutcomeStatus.UNCERTAIN]
)
def test_every_attempted_intersecting_write_invalidates_observation(status):
    write = CallEvent(2, CallRequest("write", WRITE.id, {}), ToolOutcome(status))
    recipe = EvidenceExpression.from_result("read", ("count",))
    with pytest.raises(EvidenceError, match="invalidated"):
        resolve_evidence(recipe, TOOLS, (EVENT, write))
    assert resolve_evidence(recipe, TOOLS, (EVENT, write), as_of=1).value == 7
    assert resolve_evidence(recipe, TOOLS, (EVENT, write), fresh=False).value == 7


def test_future_failed_bad_schema_and_bad_contract_sources_are_rejected():
    recipe = EvidenceExpression.from_result("read")
    with pytest.raises(EvidenceError, match="available"):
        resolve_evidence(recipe, TOOLS, (EVENT,), as_of=0)
    for outcome in (ToolOutcome(OutcomeStatus.FAILED), ToolOutcome(OutcomeStatus.SUCCESS, 7)):
        with pytest.raises(EvidenceError, match="successful"):
            resolve_evidence(recipe, TOOLS, (replace(EVENT, outcome=outcome),))
    strict = replace(
        READ,
        contract=ToolContract(
            ensures=Operation(Operator.GT, (Field(Variable("result"), "count"), literal(10)))
        ),
    )
    with pytest.raises(EvidenceError, match="contract"):
        resolve_evidence(recipe, {READ.id: strict}, (EVENT,))


def test_paths_and_transformations_are_checked_before_use():
    for path in (("absent",), (0,), ("count", "field")):
        with pytest.raises(EvidenceError, match="path"):
            resolve_evidence(EvidenceExpression.from_result("read", path), TOOLS, (EVENT,))
    with pytest.raises(EvidenceError):
        resolve_evidence(
            EvidenceExpression(
                Operation(Operator.ADD, (Variable("x"), literal(1))),
                (("x", ResultReference("read")),),
            ),
            TOOLS,
            (EVENT,),
        )


def test_disjoint_writes_and_immutable_observations_do_not_expire():
    write = CallEvent(2, CallRequest("write", WRITE.id, {}), ToolOutcome(OutcomeStatus.SUCCESS))
    recipe = EvidenceExpression.from_result("read")
    for reads in ((), ("other",)):
        tools = {**TOOLS, READ.id: replace(READ, effects=Effects(reads=reads, writes=()))}
        assert resolve_evidence(recipe, tools, (EVENT, write)).value == EVENT.outcome.result
