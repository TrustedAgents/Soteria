import os
import shutil

import pytest

from soteria import TaskType, load_configuration
from soteria.guidance.machine import PlanMachine, TrackingError
from soteria.guidance.tracker import FrontierTracker
from soteria.language.plans import ChoiceMode, PlanDefinition, State, Terminal, Transition
from soteria.runtime.session import Session
from soteria.verification.dafny.plans import generate_plan
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import ProofStatus


def plan(with_alternative=False):
    error = State("error", terminal=Terminal.ERROR, failure="Subplan return contract failed")
    states = (error,)
    if with_alternative:
        states = (
            State(
                "start",
                (Transition("bad", "error"), Transition("good", "done")),
                ChoiceMode.NONDETERMINISTIC,
            ),
            error,
            State("done", terminal=Terminal.ACCEPT),
        )
    return PlanDefinition("app.integrity", states[0].id, states)


def test_integrity_failure_cannot_be_used_as_an_accepting_witness():
    machine = PlanMachine(plan(), {})
    with pytest.raises(TrackingError) as caught:
        machine.accepted(machine.start({})[0])
    assert caught.value.code == "integrity"
    completion = FrontierTracker(machine, {}).completion()
    assert not completion.witnesses
    assert "Subplan return contract failed" in completion.issues[0]


def test_a_failed_interpretation_stays_visible_without_poisoning_a_distinct_valid_witness():
    value = plan(True)
    candidates = FrontierTracker(PlanMachine(value, {}), {}).completion()
    assert len(candidates.witnesses) == len(candidates.issues) == 1
    snapshot = load_configuration(task_types=(TaskType("app.task"),))
    run = Session(snapshot, "app.task")
    run.install_unverified_plan(value, {})
    assert run.before_finish().allowed
    assert len(run.before_finish().path_issues) == 1
    assert not run.proof_applicable


def test_an_enabled_integrity_failure_prevents_universal_static_proof():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    snapshot = load_configuration(task_types=(TaskType("app.task"),))
    report = DafnyRunner(executable).verify(generate_plan(snapshot, plan(True), "app.task", {}))
    assert not report.proved
    assert any(
        item.obligation.kind == "plan_integrity" and item.status == ProofStatus.UNKNOWN
        for item in report.results
    )
