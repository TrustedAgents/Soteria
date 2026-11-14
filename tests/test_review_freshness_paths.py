"""Independent verifier/runtime checks across decisions and invocation scopes."""

from types import SimpleNamespace

import pytest
from test_dafny_plans import runner as runner_fixture

from soteria import Effects, TaskType, ToolContract, ToolDefinition, load_configuration
from soteria.authoring import (
    Binding,
    Call,
    Decide,
    DecisionSpec,
    Field,
    Invoke,
    Operation,
    Operator,
    PlanContract,
    PlanDefinition,
    Primitive,
    RecordType,
    State,
    Terminal,
    Transition,
    Variable,
    literal,
)
from soteria.runtime.decisions import DecisionBinding
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.session import Session
from soteria.verification.service import VerificationService


@pytest.fixture
def runner():
    return runner_fixture.__wrapped__()


READ = ToolDefinition(
    "scope.read",
    RecordType(),
    Primitive.INT,
    ToolContract(ensures=Operation(Operator.EQ, (Variable("result"), literal(4)))),
    Effects(("r",), ()),
)
WRITE = ToolDefinition("scope.write", RecordType(), Primitive.UNIT, effects=Effects((), ("r",)))
SEND = ToolDefinition(
    "scope.send", RecordType((("value", Primitive.INT),)), Primitive.UNIT, effects=Effects((), ())
)


def session(plan, runner, children=()):
    snapshot = load_configuration(
        tools=(
            SimpleNamespace(
                namespace="scope.tools", version="1", types=(), tools=(READ, WRITE, SEND)
            ),
        ),
        plans=(SimpleNamespace(namespace="scope.plans", version="1", types=(), plans=children),),
        task_types=(TaskType("scope.task"),),
    )
    return Session(snapshot, "scope.task", verification=VerificationService(snapshot, runner))


def execute(run, identifier, tool, arguments=None, result=None):
    ticket = run.before_call(CallRequest(identifier, tool, arguments or {})).ticket
    assert ticket is not None
    run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, result))


def test_decision_results_retain_input_freshness_even_without_tool_origin(runner):
    decision = DecisionSpec("scope.decide", SEND.parameters, Primitive.INT)
    plan = PlanDefinition(
        "scope.decision",
        "read",
        (
            State("read", (Transition("read", "decide", action=Call(READ.id, bind="x")),)),
            State(
                "decide",
                (
                    Transition(
                        "decide",
                        "write",
                        action=Decide(decision, (Binding("value", Variable("x")),), "y"),
                    ),
                ),
            ),
            State("write", (Transition("write", "send", action=Call(WRITE.id)),)),
            State(
                "send",
                (
                    Transition(
                        "send", "done", action=Call(SEND.id, (Binding("value", Variable("y")),))
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("x", Primitive.INT), ("y", Primitive.INT))),
    )
    run = session(plan, runner)
    assert not run.verify(plan).report.proved
    run.install_unverified_plan(plan, {})
    execute(run, "read", READ.id, result=4)
    assert run.record_decision(DecisionBinding("decision", decision.id, {"value": 4}, 7)).accepted
    execute(run, "write", WRITE.id)
    assert "y" not in run.frontier.configurations[0].bindings
    assert not run.before_finish().allowed


@pytest.mark.parametrize("stale_output", (False, True))
def test_original_contract_arguments_survive_writes_but_child_variables_do_not(
    runner, stale_output
):
    child = PlanDefinition(
        "scope.child",
        "write",
        (
            State("write", (Transition("write", "done", action=Call(WRITE.id)),)),
            State(
                "done",
                terminal=Terminal.ACCEPT,
                output=Variable("value") if stale_output else literal(4),
            ),
        ),
        parameters=SEND.parameters,
        result=Primitive.INT,
        contract=PlanContract(
            ensures=Operation(Operator.EQ, (Variable("result"), Field(Variable("args"), "value")))
        ),
    )
    plan = PlanDefinition(
        "scope.parent",
        "read",
        (
            State("read", (Transition("read", "invoke", action=Call(READ.id, bind="x")),)),
            State(
                "invoke",
                (
                    Transition(
                        "invoke",
                        "done",
                        action=Invoke(child.id, (Binding("value", Variable("x")),), "y"),
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT, output=Variable("y")),
        ),
        variables=RecordType((("x", Primitive.INT), ("y", Primitive.INT))),
        result=Primitive.INT,
    )
    run = session(plan, runner, (child,))
    artifact = run.verify(plan)
    assert artifact.report.proved is not stale_output, artifact.report.diagnostics
    if artifact.report.proved:
        run.install_plan(artifact)
    else:
        run.install_unverified_plan(plan, {})
    execute(run, "read", READ.id, result=4)
    execute(run, "write", WRITE.id)
    assert run.before_finish().allowed is not stale_output
    assert run.proof_applicable is not stale_output
