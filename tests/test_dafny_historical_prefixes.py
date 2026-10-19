import pytest
from test_dafny_plans import SAFE, TASK, plan, snapshot
from test_dafny_plans import runner as base_runner

from soteria import CheckPhase, Policy, Specification, ToolContract
from soteria.authoring import Field, Operation, Operator, Variable, literal
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.verification.dafny.plans import generate_plan


@pytest.fixture
def runner():
    return base_runner.__wrapped__()


def test_replanning_to_pure_acceptance_cannot_erase_a_before_only_prefix_breach(runner):
    policy = Policy(
        "app.never",
        "No calls are allowed",
        (
            Specification(
                "app.never.spec",
                Operation(
                    Operator.EQ,
                    (
                        Operation(Operator.LENGTH, (Field(Variable("attempts"), SAFE.id),)),
                        literal(0),
                    ),
                ),
                (CheckPhase.BEFORE_CALL,),
            ),
        ),
    )
    history = (
        CallEvent(1, CallRequest("bad", SAFE.id, {}), ToolOutcome(OutcomeStatus.SUCCESS, 7)),
    )
    program = generate_plan(snapshot((policy,)), plan(), TASK.id, {}, history=history)
    assert any(
        item.kind == "history_policy" and item.subject == "app.never.spec" and item.lines
        for item in program.obligations
    )
    assert not runner.verify(program).proved
    assert program.source_map["history_assertions"]
    assert all(item["call"] == "bad" for item in program.source_map["history_assertions"].values())
    assert not set(program.source_map["history_assertions"]) & set(program.source_map["assertions"])


def test_a_later_success_cannot_hide_an_earlier_after_call_breach(runner):
    attempts = Operation(Operator.LENGTH, (Field(Variable("attempts"), SAFE.id),))
    results = Operation(Operator.LENGTH, (Field(Variable("results"), SAFE.id),))
    # The final prefix satisfies this parity rule; the first prefix did not.
    policy = Policy(
        "app.pairs",
        "Attempts occur in pairs",
        (
            Specification(
                "app.pairs.spec",
                Operation(Operator.EQ, (attempts, Operation(Operator.MUL, (results, literal(2))))),
                (CheckPhase.AFTER_CALL,),
            ),
        ),
    )
    history = (
        CallEvent(1, CallRequest("failed", SAFE.id, {}), ToolOutcome(OutcomeStatus.FAILED)),
        CallEvent(2, CallRequest("success", SAFE.id, {}), ToolOutcome(OutcomeStatus.SUCCESS, 7)),
    )
    report = runner.verify(generate_plan(snapshot((policy,)), plan(), TASK.id, {}, history=history))
    assert not report.proved


def test_bad_historical_tool_postcondition_does_not_become_an_assumed_fact(runner):
    from dataclasses import replace

    tool = replace(
        SAFE,
        contract=ToolContract(ensures=Operation(Operator.GT, (Variable("result"), literal(0)))),
    )
    history = (
        CallEvent(1, CallRequest("bad", tool.id, {}), ToolOutcome(OutcomeStatus.SUCCESS, -1)),
    )
    program = generate_plan(snapshot(tools=(tool,)), plan(), TASK.id, {}, history=history)
    assert any(
        item.kind == "history_contract" and item.subject.endswith("ensures")
        for item in program.obligations
    )
    assert not runner.verify(program).proved
