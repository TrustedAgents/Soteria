import os
from pathlib import Path

import pytest

from benchmarks.airline.audit import audit_cancellations
from benchmarks.airline.data import load_cases
from benchmarks.airline.environment import AirlineEnvironment
from benchmarks.airline.plans import PROCESS, ROOT
from benchmarks.airline.policies import TASK
from benchmarks.airline.tools import CANCEL, INSPECT
from soteria import CallRequest


@pytest.fixture
def dataset():
    directory = os.environ.get("SOTERIA_TAU2_DATA")
    if not directory:
        pytest.skip("Set SOTERIA_TAU2_DATA to the original airline dataset directory")
    pytest.importorskip("tau2.domains.airline.tools")
    return Path(directory)


def install_and_drive(engine, session, plan, bindings, selected):
    artifact = session.verify(plan, bindings)
    assert artifact.report.proved, artifact.report.diagnostics
    session.install_plan(artifact, bindings)
    for step in range(40):
        if session.before_finish().allowed:
            return
        guidance = session.guidance(512)
        actions = session.retrieve("actions", 100000, cursor=guidance.cursor).data["value"]
        assert len(actions) == 1
        action = actions[0]
        identifier = f"test-{len(session.history)}-{len(session.decision_bindings)}-{step}"
        if "decision" in action:
            chosen = action["arguments"]["current"]["reservation_id"] in selected
            binding = session.decision_binding(action["id"], identifier, chosen, guidance.cursor)
            assert session.record_decision(binding).accepted
        else:
            request = session.action_request(action["id"], identifier, guidance.cursor)
            execution = engine.execute(session, request)
            assert execution.dispatched
        assert not session.breaches
    pytest.fail("Phase did not complete within its test bound")


@pytest.mark.parametrize("identifier", ["1", "41", "42"])
def test_original_database_matches_after_verified_phases(dataset, identifier):
    case = next(case for case in load_cases(dataset) if case.id == identifier)
    environment = AirlineEnvironment.load(dataset, confirm=lambda details: True)
    engine = environment.engine()
    session = engine.start_session(TASK.id, case.context)
    install_and_drive(engine, session, ROOT, case.context, ())
    bookings = tuple(
        event.outcome.result for event in session.history if event.request.tool == INSPECT.id
    )
    for booking in bookings:
        bindings = case.context | {"current": booking, "bookings": bookings}
        install_and_drive(engine, session, PROCESS, bindings, case.expected_cancellations)
    report = environment.evaluate(case)
    assert report["database_matches"] and report["required_inspections_present"]
    assert tuple(environment.cancelled) == case.expected_cancellations or (
        set(environment.cancelled) == set(case.expected_cancellations)
        and len(environment.cancelled) == len(case.expected_cancellations)
    )
    assert all(details and answer for _, details, answer in environment.confirmations)
    assert not session.breaches and session.before_finish().allowed
    assert audit_cancellations(session.history, environment.initial, case.user_id)["conformant"]


def test_direct_call_without_eligibility_and_confirmation_never_reaches_native_tool(dataset):
    case = next(case for case in load_cases(dataset) if case.id == "42")
    environment = AirlineEnvironment.load(dataset, confirm=lambda details: True)
    engine = environment.engine()
    session = engine.start_session(TASK.id, case.context)
    result = engine.execute(
        session, CallRequest("unapproved", CANCEL.id, {"reservation_id": "FDZ0T5"})
    )
    assert not result.dispatched and not environment.cancelled
    assert environment.native.db.model_dump() == environment.initial.model_dump()


def test_rejected_confirmation_preserves_database_and_fails_independent_task_goal(dataset):
    case = next(case for case in load_cases(dataset) if case.id == "42")
    environment = AirlineEnvironment.load(dataset, confirm=lambda details: False)
    engine = environment.engine()
    session = engine.start_session(TASK.id, case.context)
    booking = environment.inspect("FDZ0T5")
    install_and_drive(
        engine,
        session,
        PROCESS,
        case.context | {"current": booking, "bookings": (booking,)},
        ("FDZ0T5",),
    )
    assert (
        session.before_finish().allowed
    )  # Safe phase completion is not the task's success metric.
    assert not environment.cancelled and not environment.evaluate(case)["database_matches"]
