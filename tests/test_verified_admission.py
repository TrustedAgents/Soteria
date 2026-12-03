from dataclasses import replace
from types import SimpleNamespace

import pytest

from soteria import Effects, Policy, Specification, TaskType, ToolDefinition, load_configuration
from soteria.language.expressions import literal
from soteria.language.plans import Call, PlanDefinition, State, Terminal, Transition
from soteria.language.types import Primitive, RecordType
from soteria.runtime.events import Alignment, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.session import Session, SessionError
from soteria.verification.reports import ObligationResult, ProofStatus, VerificationReport
from soteria.verification.service import AdmissionError, VerificationService

TOOL = ToolDefinition("app.read", RecordType(), Primitive.INT, effects=Effects((), ()))
TASK = TaskType("app.task")
PLAN = PlanDefinition(
    "app.plan",
    "start",
    (
        State("start", (Transition("read", "done", action=Call(TOOL.id)),)),
        State("done", terminal=Terminal.ACCEPT),
    ),
)


class StubRunner:
    """Host-trusted test double; actual proof correctness is tested with Dafny."""

    def __init__(self, status=ProofStatus.PROVED):
        self.status = status
        self.calls = 0

    def verify(self, program):
        self.calls += 1
        return VerificationReport(
            program,
            "test double",
            tuple(ObligationResult(item, self.status) for item in program.obligations),
            0,
        )


def service(**kwargs):
    snapshot = load_configuration(
        tools=[SimpleNamespace(namespace="app.tools", version="1", types=(), tools=(TOOL,))],
        task_types=(TASK,),
    )
    return VerificationService(snapshot, StubRunner(), **kwargs)


def test_repeated_exact_verification_reuses_proof_but_changed_inputs_do_not():
    verifier = service()
    value = replace(PLAN, parameters=RecordType((("x", Primitive.INT),)))
    first = verifier.verify(value, TASK.id, {"x": 1}, {})
    assert verifier.verify(value, TASK.id, {"x": 1}, {}) is first
    second = verifier.verify(value, TASK.id, {"x": 2}, {})
    assert second is not first
    assert verifier.runner.calls == 2
    with pytest.raises(AdmissionError, match="premises"):
        verifier.validate(first, TASK.id, {"x": 2}, {})


def test_mutated_and_foreign_artifacts_have_no_admission_authority():
    verifier = service()
    artifact = verifier.verify(PLAN, TASK.id, {}, {})
    for altered in (replace(artifact), replace(artifact, plan=replace(PLAN, version="2"))):
        with pytest.raises(AdmissionError, match="issued"):
            verifier.validate(altered, TASK.id, {}, {})
    with pytest.raises(AdmissionError, match="issued"):
        service().validate(artifact, TASK.id, {}, {})


def test_changed_history_invalidates_admission_and_reverification_keeps_actual_events():
    verifier = service()
    run = Session(verifier.snapshot, TASK.id, verification=verifier)
    artifact = run.verify(PLAN)
    run.install_plan(artifact)
    assert run.proof_applicable
    ticket = run.before_call(CallRequest("extra", TOOL.id, {}, Alignment.OFF_PLAN)).ticket
    run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, 1))
    assert not run.proof_applicable
    with pytest.raises(AdmissionError, match="premises"):
        run.install_plan(artifact)
    current = run.verify(PLAN)
    run.install_plan(current)
    assert len(run.history) == 1
    assert run.proof_applicable
    ticket = run.before_call(CallRequest("planned", TOOL.id, {})).ticket
    run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, 2))
    assert run.proof_applicable and run.before_finish().allowed


def test_unproved_artifact_is_rejected_and_failed_runs_are_not_cached():
    verifier = service()
    verifier.runner.status = ProofStatus.UNKNOWN
    for _ in range(2):
        artifact = verifier.verify(PLAN, TASK.id, {}, {})
        with pytest.raises(AdmissionError, match="every obligation"):
            verifier.validate(artifact, TASK.id, {}, {})
    assert verifier.runner.calls == 2


def test_generation_failure_preserves_every_policy_phase_without_invoking_runner():
    policy = Policy(
        "app.rule",
        "Retain the entire coverage manifest",
        (Specification("app.rule.spec", literal(True)),),
    )
    snapshot = load_configuration(
        task_types=(TASK,),
        policies=[
            SimpleNamespace(namespace="app.rules", version="1", types=(), policies=(policy,))
        ],
    )
    verifier = VerificationService(snapshot, StubRunner())
    artifact = verifier.verify(PLAN, TASK.id, {}, {})  # The tool is undeclared.
    assert verifier.runner.calls == 0
    # One obligation per placement: a prefix-closed formula is checked at terminals.
    policies = [item for item in artifact.report.results if item.obligation.kind == "policy"]
    assert [item.obligation.phase for item in policies] == ["terminal"]
    assert all(item.status == ProofStatus.ERROR for item in artifact.report.results)


def test_generation_limits_are_explicitly_unsupported():
    verifier = service(expansion_limit=1)
    artifact = verifier.verify(PLAN, TASK.id, {}, {})
    assert not artifact.report.proved
    assert artifact.report.results[0].status == ProofStatus.UNSUPPORTED
    assert verifier.runner.calls == 0


def test_verification_waits_for_pending_outcomes_and_failure_ends_proof_applicability():
    verifier = service(cache_size=0)
    run = Session(verifier.snapshot, TASK.id, verification=verifier)
    run.install_plan(run.verify(PLAN))
    ticket = run.before_call(CallRequest("read", TOOL.id, {})).ticket
    with pytest.raises(SessionError, match="pending"):
        run.verify(PLAN)
    run.after_call(ticket, ToolOutcome(OutcomeStatus.FAILED))
    assert not run.proof_applicable
