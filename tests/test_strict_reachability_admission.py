"""Reachability is requested explicitly and cannot be confused with safety."""

import pytest
from test_verified_admission import StubRunner

from soteria import TaskType, load_configuration
from soteria.language.expressions import Variable, literal
from soteria.language.plans import PlanDefinition, State, Terminal, Transition
from soteria.language.types import Primitive, RecordType
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import ProofStatus
from soteria.verification.service import AdmissionError, VerificationService

TASK = TaskType("app.task")


def plan(parameterized=False):
    guard = Variable("take") if parameterized else literal(False)
    return PlanDefinition(
        "app.reachable",
        "start",
        (
            State("start", (Transition("branch", "branch", guard), Transition("skip", "done"))),
            State("branch", (Transition("end", "done"),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
        parameters=RecordType((("take", Primitive.BOOL),)) if parameterized else RecordType(),
    )


@pytest.fixture
def runner():
    backend = DafnyRunner(timeout_seconds=20)
    if not backend.executable:
        pytest.skip("Requires real Dafny")
    return backend


def test_safety_proof_remains_scoped_but_strict_mode_rejects_dead_authored_state(runner):
    snapshot = load_configuration(task_types=(TASK,))
    safety = VerificationService(snapshot, runner)
    assert safety.verify(plan(), TASK.id, {}, {}).report.proved
    strict = VerificationService(snapshot, runner, reachability_scope="concrete_session")
    artifact = strict.verify(plan(), TASK.id, {}, {})
    assert not artifact.report.proved
    states = {
        item.obligation.subject: item.status
        for item in artifact.report.results
        if item.obligation.kind == "state_reachability"
    }
    assert states == {"start": ProofStatus.PROVED, "branch": ProofStatus.DISPROVED}
    with pytest.raises(AdmissionError, match="every obligation"):
        strict.validate(artifact, TASK.id, {}, {})


def test_parameterized_reachability_is_explicit_and_receipts_pin_analysis_scope(runner):
    snapshot = load_configuration(task_types=(TASK,))
    verifier = VerificationService(snapshot, runner, reachability_scope="parameterized_inputs")
    artifact = verifier.verify(plan(True), TASK.id, {"take": False}, {})
    assert artifact.report.proved, artifact.report.diagnostics
    verifier.validate(artifact, TASK.id, {"take": False}, {})
    assert verifier.verify(plan(True), TASK.id, {"take": False}, {}) is artifact
    verifier.reachability_scope = "concrete_session"
    with pytest.raises(AdmissionError, match="premises"):
        verifier.validate(artifact, TASK.id, {"take": False}, {})
    assert not verifier.verify(plan(True), TASK.id, {"take": False}, {}).report.proved


def test_unknown_solver_outcomes_never_establish_absence_or_admission():
    snapshot = load_configuration(task_types=(TASK,))
    verifier = VerificationService(
        snapshot, StubRunner(ProofStatus.UNKNOWN), reachability_scope="concrete_session"
    )
    artifact = verifier.verify(plan(), TASK.id, {}, {})
    results = [
        item for item in artifact.report.results if item.obligation.kind == "state_reachability"
    ]
    assert results and all(item.status == ProofStatus.UNKNOWN for item in results)
    assert not artifact.report.proved


def test_existential_reachability_does_not_replace_universal_nonblocking(runner):
    value = PlanDefinition(
        "app.stuck",
        "start",
        (
            State("start", (Transition("maybe", "done", Variable("take")),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
        parameters=RecordType((("take", Primitive.BOOL),)),
    )
    verifier = VerificationService(
        load_configuration(task_types=(TASK,)), runner, reachability_scope="parameterized_inputs"
    )
    artifact = verifier.verify(value, TASK.id, {"take": False}, {})
    assert not artifact.report.proved
    assert any(
        item.status != ProofStatus.PROVED
        for item in artifact.report.results
        if item.obligation.kind == "nonblocking"
    )
