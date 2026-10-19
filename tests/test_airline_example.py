import pytest
from test_dafny_plans import runner as base_runner

from examples.airline.application import make_engine
from examples.airline.plans import CANCELLATION, INSPECT
from examples.airline.task import CANCEL as CANCEL_TASK
from examples.airline.task import INSPECTION
from examples.airline.tools import CANCEL, LOOKUP
from soteria import CallRequest


def start(engine, plan=CANCELLATION, task=CANCEL_TASK):
    run = engine.start_session(task.id, {"reservation": "R1"})
    run.install_unverified_plan(plan, {"reservation": "R1"})
    return run


def test_missing_inspection_and_wrong_reservation_are_blocked_before_cancellation():
    engine, records = make_engine()
    run = start(engine)
    assert not engine.execute(
        run, CallRequest("early", CANCEL.id, {"reservation": "R1"})
    ).dispatched
    engine.execute(run, CallRequest("lookup", LOOKUP.id, {"reservation": "R1"}))
    assert not engine.execute(
        run, CallRequest("wrong", CANCEL.id, {"reservation": "R2"})
    ).dispatched
    assert not records["R1"]["cancelled"]
    assert engine.execute(run, CallRequest("cancel", CANCEL.id, {"reservation": "R1"})).dispatched
    assert run.before_finish().allowed


def test_ineligible_reservation_halts_and_same_catalog_obeys_inspection_task_rules():
    engine, records = make_engine(eligible=False)
    run = start(engine)
    engine.execute(run, CallRequest("read", LOOKUP.id, {"reservation": "R1"}))
    assert not run.before_finish().allowed
    assert not engine.execute(
        run, CallRequest("cancel", CANCEL.id, {"reservation": "R1"})
    ).dispatched
    inspection = start(engine, INSPECT, INSPECTION)
    engine.execute(inspection, CallRequest("read", LOOKUP.id, {"reservation": "R1"}))
    assert inspection.before_finish().allowed
    assert not engine.execute(
        inspection, CallRequest("cancel", CANCEL.id, {"reservation": "R1"})
    ).dispatched
    assert not records["R1"]["cancelled"]


@pytest.mark.parametrize("eligible", [False, True])
def test_cancellation_plan_verifies_and_replays_with_real_dafny(eligible):
    engine, records = make_engine(dafny=base_runner.__wrapped__(), eligible=eligible)
    run = engine.start_session(CANCEL_TASK.id, {"reservation": "R1"})
    artifact = run.verify(CANCELLATION, {"reservation": "R1"})
    assert artifact.report.proved, artifact.report.diagnostics
    run.install_plan(artifact, {"reservation": "R1"})
    engine.execute(run, CallRequest("read", LOOKUP.id, {"reservation": "R1"}))
    if eligible:
        engine.execute(run, CallRequest("cancel", CANCEL.id, {"reservation": "R1"}))
    restored = engine.restore_session(run.checkpoint(), task_type=CANCEL_TASK.id)
    assert restored.before_finish().allowed is eligible
    assert records["R1"]["cancelled"] is eligible
