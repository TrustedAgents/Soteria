"""Modular proof outcomes never replace actual child execution or freshness."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_modular_summaries import TASK, configuration
from test_modular_summaries import runner as runner_fixture
from test_subplan_compilation import CHILD, TOOL

from soteria import Effects, ToolDefinition, load_configuration
from soteria.authoring import (
    Binding,
    Call,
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
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.session import Session
from soteria.verification.service import VerificationService


@pytest.fixture
def runner():
    return runner_fixture.__wrapped__()


def parent(child, arguments=(), parameters=RecordType()):
    return PlanDefinition(
        "app.parent",
        "invoke",
        (
            State(
                "invoke",
                (Transition("invoke", "done", action=Invoke(child.id, arguments, "value")),),
            ),
            State("done", terminal=Terminal.ACCEPT, output=Variable("value")),
        ),
        parameters=parameters,
        variables=RecordType((("value", Primitive.INT),)),
        result=Primitive.INT,
    )


def test_halt_only_certified_child_never_makes_runtime_parent_accept(runner):
    child = replace(
        CHILD,
        entry="halt",
        states=(State("halt", terminal=Terminal.HALT),),
        contract=PlanContract(ensures=literal(False)),
    )
    plan = parent(child)
    verifier = VerificationService(configuration(child=child), runner, modular=True)
    artifact = verifier.verify(plan, TASK.id, {}, {})
    assert artifact.report.proved, artifact.report.diagnostics
    assert artifact.report.program.source_map["summaries"][0]["halt_possible"]
    run = Session(verifier.snapshot, TASK.id, verification=verifier)
    run.install_plan(artifact)
    assert not run.before_finish().allowed
    assert (
        run._tracker.machine.states[run.frontier.configurations[0].state].terminal == Terminal.HALT
    )


@pytest.mark.parametrize("allow", (False, True))
def test_halt_and_return_alternatives_preserve_actual_child_outcome(runner, allow):
    child = replace(
        CHILD,
        entry="choose",
        states=(
            State(
                "choose",
                (Transition("yes", "done", guard=Variable("allow")), Transition("no", "halt")),
            ),
            State("done", terminal=Terminal.ACCEPT, output=literal(7)),
            State("halt", terminal=Terminal.HALT),
        ),
        parameters=RecordType((("allow", Primitive.BOOL),)),
        contract=PlanContract(ensures=Operation(Operator.EQ, (Variable("result"), literal(7)))),
    )
    plan = parent(child, (Binding("allow", literal(allow)),))
    verifier = VerificationService(configuration(child=child), runner, modular=True)
    artifact = verifier.verify(plan, TASK.id, {}, {})
    assert artifact.report.proved, artifact.report.diagnostics
    run = Session(verifier.snapshot, TASK.id, verification=verifier)
    run.install_plan(artifact)
    assert run.before_finish().allowed is allow
    if allow:
        assert run.before_finish().witness.output == 7


def test_failed_certified_child_call_cannot_return_or_preserve_proof_applicability(runner):
    verifier = VerificationService(configuration(), runner, modular=True)
    plan = parent(CHILD)
    artifact = verifier.verify(plan, TASK.id, {}, {})
    assert artifact.report.proved, artifact.report.diagnostics
    assert artifact.report.program.source_map["summaries"][0]["execution_failure_possible"]
    run = Session(verifier.snapshot, TASK.id, verification=verifier)
    run.install_plan(artifact)
    ticket = run.before_call(CallRequest("read", TOOL.id, {})).ticket
    run.after_call(ticket, ToolOutcome(OutcomeStatus.FAILED))
    assert not run.before_finish().allowed and not run.proof_applicable


def test_disjoint_writes_leave_certified_read_result_fresh_and_usable(runner):
    read = replace(TOOL, effects=Effects(("r",), ()))
    write = ToolDefinition(
        "app.write", RecordType(), Primitive.UNIT, effects=Effects((), ("other",))
    )
    snapshot = load_configuration(
        tools=(SimpleNamespace(namespace="app.tools", version="1", types=(), tools=(read, write)),),
        plans=(SimpleNamespace(namespace="app.plans", version="1", types=(), plans=(CHILD,)),),
        task_types=(TASK,),
    )
    plan = PlanDefinition(
        "app.parent",
        "invoke",
        (
            State(
                "invoke", (Transition("invoke", "write", action=Invoke(CHILD.id, bind="value")),)
            ),
            State("write", (Transition("write", "done", action=Call(write.id)),)),
            State("done", terminal=Terminal.ACCEPT, output=Variable("value")),
        ),
        variables=RecordType((("value", Primitive.INT),)),
        result=Primitive.INT,
    )
    verifier = VerificationService(snapshot, runner, modular=True)
    artifact = verifier.verify(plan, TASK.id, {}, {})
    assert artifact.report.proved, artifact.report.diagnostics
    run = Session(snapshot, TASK.id, verification=verifier)
    run.install_plan(artifact)
    for identifier, tool, result in (("read", read.id, 7), ("write", write.id, None)):
        ticket = run.before_call(CallRequest(identifier, tool, {})).ticket
        run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, result))
    assert run.before_finish().allowed and run.before_finish().witness.output == 7
    assert run.proof_applicable
