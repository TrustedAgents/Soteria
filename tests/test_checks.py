from types import SimpleNamespace

from soteria import (
    Policy,
    Specification,
    TaskType,
    ToolContract,
    ToolDefinition,
    load_configuration,
)
from soteria.interfaces.policies import CheckPhase
from soteria.language.expressions import (
    Field,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Variable,
    literal,
)
from soteria.language.types import Primitive, RecordType
from soteria.language.values import freeze
from soteria.runtime.checks import CheckStatus, check_outcome, check_policies, check_precondition
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome

TOOL = ToolDefinition("sample.read", RecordType(), Primitive.INT)
TASK = TaskType("sample.task")


def configuration(policy):
    return load_configuration(
        tools=[SimpleNamespace(namespace="sample.tools", version="1", types=(), tools=(TOOL,))],
        policies=[
            SimpleNamespace(namespace="sample.rules", version="1", types=(), policies=(policy,))
        ],
        task_types=[TASK],
    )


def test_result_dependent_rule_is_rechecked_after_actual_result():
    formula = Quantifier(
        QuantifierKind.ALL,
        "call",
        Field(Variable("results"), TOOL.id),
        Operation(Operator.GE, (Field(Variable("call"), "result"), literal(0))),
    )
    snapshot = configuration(
        Policy(
            "sample.positive",
            "Results must be nonnegative",
            (Specification("sample.positive.spec", formula),),
        )
    )
    request = CallRequest("one", TOOL.id, {})
    before = check_policies(
        snapshot, TASK.id, freeze({}), (), CheckPhase.BEFORE_CALL, pending=request
    )
    assert before[0].status == CheckStatus.SATISFIED
    event = CallEvent(1, request, ToolOutcome(OutcomeStatus.SUCCESS, -1))
    after = check_policies(snapshot, TASK.id, freeze({}), (event,), CheckPhase.AFTER_CALL)
    assert after[0].status == CheckStatus.VIOLATED
    assert after[0].blocks


def test_completion_witness_is_pending_then_required():
    formula = Quantifier(
        QuantifierKind.ANY, "call", Field(Variable("results"), TOOL.id), literal(True)
    )
    spec = Specification("sample.witness.spec", formula, (CheckPhase.FINISH,))
    snapshot = configuration(Policy("sample.witness", "Require a successful read", (spec,)))
    before = check_policies(snapshot, TASK.id, freeze({}), (), CheckPhase.BEFORE_CALL)
    assert before[0].status == CheckStatus.PENDING
    assert not before[0].blocks
    finish = check_policies(snapshot, TASK.id, freeze({}), (), CheckPhase.FINISH)
    assert finish[0].status == CheckStatus.VIOLATED
    assert finish[0].blocks


def test_missing_formal_rule_never_becomes_success():
    snapshot = configuration(Policy("sample.unformalized", "Check a business rule", ()))
    result = check_policies(snapshot, TASK.id, freeze({}), (), CheckPhase.BEFORE_CALL)[0]
    assert result.status == CheckStatus.UNCHECKABLE
    assert result.blocks


def test_contract_schema_checks_cannot_be_bypassed_by_true_formulas():
    tool = ToolDefinition("sample.echo", RecordType((("id", Primitive.INT),)), Primitive.INT)
    assert check_precondition(tool, freeze({"id": True})).status == CheckStatus.ERROR
    assert check_outcome(tool, freeze({"id": True}), ToolOutcome(OutcomeStatus.SUCCESS, 1))[
        0
    ].blocks
    assert check_outcome(tool, freeze({"id": 1}), ToolOutcome(OutcomeStatus.SUCCESS, True))[
        0
    ].blocks
    assert check_outcome(tool, freeze({"id": 1}), ToolOutcome(OutcomeStatus.FAILED)) == ()


def test_contract_failure_is_a_violation_not_a_schema_failure():
    tool = ToolDefinition(
        "sample.positive",
        RecordType(),
        Primitive.INT,
        ToolContract(ensures=Operation(Operator.GT, (Variable("result"), literal(0)))),
    )
    assert (
        check_outcome(tool, freeze({}), ToolOutcome(OutcomeStatus.SUCCESS, -1))[0].status
        == CheckStatus.VIOLATED
    )


def test_invalid_history_is_explicit_even_for_a_constant_true_policy():
    snapshot = configuration(
        Policy(
            "sample.always", "A formal rule", (Specification("sample.always.spec", literal(True)),)
        )
    )
    event = CallEvent(
        1, CallRequest("one", TOOL.id, {}), ToolOutcome(OutcomeStatus.SUCCESS, "wrong type")
    )
    result = check_policies(snapshot, TASK.id, freeze({}), (event,), CheckPhase.AFTER_CALL)[0]
    assert result.status == CheckStatus.ERROR
    assert result.blocks
