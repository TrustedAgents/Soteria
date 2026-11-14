"""Differential regressions for values whose observations have been invalidated."""

import os
import shutil
from types import SimpleNamespace

import pytest

from soteria import Effects, TaskType, ToolDefinition, load_configuration
from soteria.language.expressions import Operation, Operator, Variable, literal
from soteria.language.plans import Binding, Call, PlanDefinition, State, Terminal, Transition
from soteria.language.types import Primitive, RecordType
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.session import Session
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.service import AdmissionError, VerificationService


@pytest.fixture
def runner():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    return DafnyRunner(executable)


def scenario(
    *,
    reread=False,
    disjoint=False,
    wildcard=False,
    read_write=False,
    derived=False,
    overwrite=False,
    same_transition=False,
    guard=False,
    output=False,
    boolean=None,
):
    typ = Primitive.BOOL if boolean is not None else Primitive.INT
    read = ToolDefinition("fresh.read", RecordType(), typ, effects=Effects(("resource",), ()))
    write = ToolDefinition(
        "fresh.write",
        RecordType(),
        typ,
        effects=Effects(("resource",), ("*" if wildcard else "other" if disjoint else "resource",)),
    )
    send = ToolDefinition(
        "fresh.send", RecordType((("value", typ),)), Primitive.UNIT, effects=Effects((), ())
    )
    task = TaskType("fresh.task")
    snapshot = load_configuration(
        tools=[
            SimpleNamespace(
                namespace="fresh.tools", version="1", types=(), tools=(read, write, send)
            )
        ],
        task_types=(task,),
    )
    expr = Variable("y" if derived or same_transition else "x")
    if boolean is not None:
        op, decisive, reverse = boolean
        operands = (literal(decisive), Variable("x"))
        expr = Operation(op, operands[::-1] if reverse else operands)
    states = [
        State(
            "read",
            (
                Transition(
                    "read_call",
                    "write",
                    action=Call(read.id, bind="x"),
                    updates=(Binding("y", Variable("x")),) if derived else (),
                ),
            ),
        )
    ]
    target = "reread" if reread else "overwrite" if overwrite else "send"
    states.append(
        State(
            "write",
            (
                Transition(
                    "write_call",
                    target,
                    action=Call(write.id, bind="x" if read_write else None),
                    updates=(Binding("y", Variable("x")),) if same_transition else (),
                ),
            ),
        )
    )
    if reread:
        states.append(
            State("reread", (Transition("reread_call", "send", action=Call(read.id, bind="x")),))
        )
    if overwrite:
        states.append(
            State(
                "overwrite",
                (Transition("overwrite_value", "send", updates=(Binding("x", literal(9)),)),),
            )
        )
    if guard:
        states.append(
            State(
                "send", (Transition("guard_value", "done", Operation(Operator.EQ, (expr, expr))),)
            )
        )
    elif output:
        states.append(State("send", terminal=Terminal.ACCEPT, output=expr))
    else:
        states.append(
            State(
                "send",
                (Transition("send_call", "done", action=Call(send.id, (Binding("value", expr),))),),
            )
        )
    if not output:
        states.append(State("done", terminal=Terminal.ACCEPT))
    plan = PlanDefinition(
        "fresh.plan",
        "read",
        tuple(states),
        variables=RecordType((("x", typ), ("y", typ))),
        result=typ if output else Primitive.UNIT,
    )
    return snapshot, task, plan


def execute(session, tool, value):
    ticket = session.before_call(CallRequest(f"call{len(session.history)}", tool, {})).ticket
    assert ticket is not None
    session.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, value))


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"derived": True},
        {"same_transition": True},
        {"wildcard": True},
        {"guard": True},
        {"output": True},
    ],
)
def test_stale_continuation_cannot_receive_full_proof(runner, options):
    snapshot, task, plan = scenario(**options)
    run = Session(snapshot, task.id, verification=VerificationService(snapshot, runner))
    artifact = run.verify(plan)
    assert not artifact.report.proved, artifact.report.diagnostics
    assert any(item.kind == "freshness" for item in artifact.report.program.obligations)
    with pytest.raises(AdmissionError):
        run.install_plan(artifact)
    run.install_unverified_plan(plan, {})
    execute(run, "fresh.read", 4)
    execute(run, "fresh.write", 5)
    assert "x" not in run.frontier.configurations[0].bindings
    assert not run.before_finish().allowed
    assert not run.proof_applicable


@pytest.mark.parametrize(
    "options", [{"reread": True}, {"disjoint": True}, {"read_write": True}, {"overwrite": True}]
)
def test_fresh_or_independent_continuations_prove_and_complete(runner, options):
    snapshot, task, plan = scenario(**options)
    run = Session(snapshot, task.id, verification=VerificationService(snapshot, runner))
    artifact = run.verify(plan)
    assert artifact.report.proved, artifact.report.diagnostics
    run.install_plan(artifact)
    execute(run, "fresh.read", 4)
    execute(run, "fresh.write", 5)
    if options.get("reread"):
        execute(run, "fresh.read", 6)
    value = (
        6
        if options.get("reread")
        else 5
        if options.get("read_write")
        else 9
        if options.get("overwrite")
        else 4
    )
    ticket = run.before_call(CallRequest("send", "fresh.send", {"value": value})).ticket
    assert ticket is not None
    run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, None))
    assert run.before_finish().allowed
    assert run.proof_applicable


@pytest.mark.parametrize(
    "boolean",
    [
        (Operator.OR, True, False),
        (Operator.OR, True, True),
        (Operator.AND, False, False),
        (Operator.AND, False, True),
    ],
)
def test_three_valued_booleans_can_ignore_unavailable_operands(runner, boolean):
    snapshot, task, plan = scenario(boolean=boolean)
    run = Session(snapshot, task.id, verification=VerificationService(snapshot, runner))
    artifact = run.verify(plan)
    assert artifact.report.proved, artifact.report.diagnostics
    run.install_plan(artifact)
    execute(run, "fresh.read", False)
    execute(run, "fresh.write", True)
    ticket = run.before_call(CallRequest("send", "fresh.send", {"value": boolean[1]})).ticket
    assert ticket is not None
    run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, None))
    assert run.before_finish().allowed
