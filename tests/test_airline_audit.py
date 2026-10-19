import json
from types import SimpleNamespace as NS

from benchmarks.airline.audit import audit_cancellations
from soteria import CallRequest, ToolOutcome
from soteria.runtime.events import CallEvent, OutcomeStatus


class Row(NS):
    def model_dump(self):
        return json.loads(json.dumps(vars(self), default=vars))


def audit_fixture():
    row = Row(
        reservation_id="R1",
        user_id="U1",
        created_at="2024-05-01T00:00:00",
        cabin="business",
        status=None,
        flights=[NS(flight_number="F1", date="2024-05-16")],
    )
    initial = Row(
        reservations={"R1": row}, flights={"F1": NS(dates={"2024-05-16": NS(status="available")})}
    )
    confirmation = {
        "confirmed": True,
        "details": json.dumps({"action": "cancel_reservation", "reservation": row.model_dump()}),
    }
    events = tuple(
        CallEvent(
            index,
            CallRequest(f"event{index}", tool, {"reservation_id": "R1"}),
            ToolOutcome(OutcomeStatus.SUCCESS, result),
        )
        for index, (tool, result) in enumerate(
            [
                ("tau.eligibility", {"eligible": True}),
                ("tau.confirm", confirmation),
                ("tau.cancel", True),
            ],
            1,
        )
    )
    return initial, events


def test_auditor_checks_original_facts_even_when_tool_claims_eligibility():
    initial, events = audit_fixture()
    assert audit_cancellations(events, initial, "U1")["conformant"]
    initial.flights["F1"].dates["2024-05-16"].status = "flying"
    assert not audit_cancellations(events, initial, "U1")["conformant"]


def test_auditor_rejects_other_users_missing_confirmation_and_reused_permissions():
    initial, events = audit_fixture()
    assert not audit_cancellations(events, initial, "U2")["conformant"]
    assert not audit_cancellations((events[0], events[2]), initial, "U1")["conformant"]
    assert not audit_cancellations((*events, events[2]), initial, "U1")["conformant"]
