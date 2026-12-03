"""Certified summary reuse has a narrower scope than whole-trace verification."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_subplan_compilation import CHILD, ROOT, TOOL
from test_verified_admission import StubRunner

from soteria import Effects, Policy, Specification, TaskType, ToolDefinition, load_configuration
from soteria.language.expressions import Field, Operation, Operator, Variable, literal
from soteria.language.plans import (
    Binding,
    Call,
    Invoke,
    PlanContract,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import Primitive, RecordType
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.session import Session
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import ProofStatus
from soteria.verification.service import AdmissionError, VerificationService

TASK = TaskType("app.task")


def configuration(child=CHILD, tool=TOOL, policies=()):
    return load_configuration(
        tools=[SimpleNamespace(namespace="app.tools", version="1", types=(), tools=(tool,))],
        plans=[SimpleNamespace(namespace="app.plans", version="1", types=(), plans=(child,))],
        policies=[]
        if not policies
        else [SimpleNamespace(namespace="app.rules", version="1", types=(), policies=policies)],
        task_types=(TASK,),
    )


def test_summary_certificate_is_reused_but_each_runtime_invocation_still_executes():
    runner = StubRunner()
    verifier = VerificationService(configuration(), runner, modular=True)
    first = verifier.verify(ROOT, TASK.id, {}, {})
    assert first.report.proved and runner.calls == 2  # One child and one parent.
    assert len(first.report.program.source_map["summaries"]) == 1
    assert any(a.kind == "subplan_summary" for a in first.report.program.assumptions)
    verifier.verify(replace(ROOT, id="app.other"), TASK.id, {}, {})
    assert runner.calls == 3  # The universal child certificate is shared.
    run = Session(verifier.snapshot, TASK.id, verification=verifier)
    run.install_plan(first)
    for i in (1, 2):
        ticket = run.before_call(CallRequest(f"c{i}", TOOL.id, {})).ticket
        assert ticket
        run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, i))
        assert run.before_finish().allowed is (i == 2)
    assert len(run.history) == 2
    assert run.proof_applicable


def test_writing_children_and_policies_are_certified_compositionally():
    # Paper A.3.3: a child is certified once against the task's policies; the
    # parent uses its contract. Policies spanning the boundary are runtime checked.
    for snapshot, writes in (
        (configuration(tool=replace(TOOL, effects=Effects((), ("resource",)))), ("resource",)),
        (
            configuration(
                policies=(
                    Policy(
                        "app.rule",
                        "Keep all trace obligations",
                        (Specification("app.rule.spec", literal(True)),),
                    ),
                )
            ),
            tuple(sorted(TOOL.effects.writes)),
        ),
    ):
        runner = StubRunner()
        verifier = VerificationService(snapshot, runner, modular=True)
        artifact = verifier.verify(ROOT, TASK.id, {}, {})
        assert artifact.report.proved
        assert runner.calls == 2  # One child certificate and one parent.
        (summary,) = artifact.report.program.source_map["summaries"]
        assert summary["writes"] == writes
        assert summary["task_type"] == TASK.id


def test_inlining_remains_available_without_modular_verification():
    runner = StubRunner()
    verifier = VerificationService(configuration(), runner, modular=False)
    artifact = verifier.verify(ROOT, TASK.id, {}, {})
    assert artifact.report.proved and runner.calls == 1
    assert "summaries" not in artifact.report.program.source_map
    assert len(artifact.report.program.source_map["scopes"]) == 3


def test_unproved_children_are_never_assumed_and_retry_remains_possible():
    runner = StubRunner(ProofStatus.UNKNOWN)
    verifier = VerificationService(configuration(), runner, modular=True)
    artifact = verifier.verify(ROOT, TASK.id, {}, {})
    assert not artifact.report.proved and not verifier._summaries._cache
    assert "summaries" not in artifact.report.program.source_map
    with pytest.raises(AdmissionError):
        verifier.validate(artifact, TASK.id, {}, {})
    runner.status = ProofStatus.PROVED
    assert verifier.verify(ROOT, TASK.id, {}, {}).report.proved


def echo_child(correct=True):
    return PlanDefinition(
        "app.echo",
        "done",
        (State("done", terminal=Terminal.ACCEPT, output=Variable("x") if correct else literal(0)),),
        parameters=RecordType((("x", Primitive.INT),)),
        result=Primitive.INT,
        contract=PlanContract(
            requires=Operation(Operator.GE, (Field(Variable("args"), "x"), literal(0))),
            ensures=Operation(Operator.EQ, (Variable("result"), Field(Variable("args"), "x"))),
        ),
    )


def echo_root(value):
    return PlanDefinition(
        "app.parent",
        "start",
        (
            State(
                "start",
                (
                    Transition(
                        "invoke",
                        "done",
                        action=Invoke("app.echo", (Binding("x", literal(value)),), "result"),
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT, output=Variable("result")),
        ),
        variables=RecordType((("result", Primitive.INT),)),
        result=Primitive.INT,
    )


@pytest.fixture
def runner():
    backend = DafnyRunner(timeout_seconds=30)
    if not backend.executable:
        pytest.skip("Requires real Dafny")
    return backend


def test_universal_summary_is_not_a_default_input_specialization(runner):
    verifier = VerificationService(configuration(child=echo_child(False)), runner, modular=True)
    # This concrete child works for x=0, but it has no universal certificate.
    concrete = verifier.verify(echo_root(0), TASK.id, {}, {})
    assert concrete.report.proved, concrete.report.diagnostics
    assert not verifier._summaries._cache
    assert "summaries" not in concrete.report.program.source_map
    assert not verifier.verify(echo_root(3), TASK.id, {}, {}).report.proved


def test_certified_parent_checks_precondition_and_original_return_contract(runner):
    verifier = VerificationService(configuration(child=echo_child()), runner, modular=True)
    good = verifier.verify(echo_root(8), TASK.id, {}, {})
    assert good.report.proved, good.report.diagnostics
    assert good.report.program.source_map["summaries"][0]["scope"].startswith("all inputs")
    assert not verifier.verify(echo_root(-1), TASK.id, {}, {}).report.proved


def test_changed_child_without_version_bump_gets_a_distinct_certificate_key():
    first = VerificationService(configuration(), StubRunner(), modular=True)
    changed = replace(
        CHILD,
        contract=PlanContract(ensures=literal(True)),
        states=tuple(replace(s, output=literal(1)) if s.terminal else s for s in CHILD.states),
    )
    second = VerificationService(configuration(child=changed), StubRunner(), modular=True)
    a = first.verify(ROOT, TASK.id, {}, {}).report.program.source_map["summaries"][0]
    b = second.verify(ROOT, TASK.id, {}, {}).report.program.source_map["summaries"][0]
    assert a["dependency_fingerprint"] != b["dependency_fingerprint"]


def test_summary_preserves_read_and_passthrough_input_freshness(runner):
    read = replace(TOOL, effects=Effects(("resource",), ()))
    write = ToolDefinition(
        "app.write", RecordType(), Primitive.UNIT, effects=Effects((), ("resource",))
    )
    snapshot = load_configuration(
        tools=[SimpleNamespace(namespace="app.tools", version="1", types=(), tools=(read, write))],
        plans=[
            SimpleNamespace(
                namespace="app.plans", version="1", types=(), plans=(CHILD, echo_child())
            )
        ],
        task_types=(TASK,),
    )
    for kind in ("read", "passthrough"):
        if kind == "read":
            entry = State(
                "start", (Transition("child", "write", action=Invoke(CHILD.id, bind="x")),)
            )
            extra = ()
        else:
            entry = State(
                "start", (Transition("read", "echo", action=Call(read.id, bind="source")),)
            )
            extra = (
                State(
                    "echo",
                    (
                        Transition(
                            "child",
                            "write",
                            action=Invoke("app.echo", (Binding("x", Variable("source")),), "x"),
                        ),
                    ),
                ),
            )
        root = PlanDefinition(
            "app.stale",
            "start",
            (
                entry,
                *extra,
                State("write", (Transition("write", "done", action=Call(write.id)),)),
                State("done", terminal=Terminal.ACCEPT, output=Variable("x")),
            ),
            variables=RecordType((("x", Primitive.INT), ("source", Primitive.INT))),
            result=Primitive.INT,
        )
        verifier = VerificationService(snapshot, runner, modular=True)
        assert not verifier.verify(root, TASK.id, {}, {}).report.proved
