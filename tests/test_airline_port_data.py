import json
from copy import deepcopy

import pytest

from benchmarks.airline.data import TASK_IDS, load_cases, source_manifest
from benchmarks.airline.eligibility import cancellation_facts


def test_loader_keeps_grading_answers_separate_from_visible_task_context(tmp_path):
    tasks = [
        {
            "id": identifier,
            "initial_state": None,
            "user_scenario": {
                "instructions": {
                    "known_info": "Your user id is user_one.",
                    "reason_for_call": "Cancel my conflicting bookings.",
                    "task_instructions": "Keep bookings for other passengers.",
                }
            },
            "evaluation_criteria": {
                "actions": [
                    {"name": "cancel_reservation", "arguments": {"reservation_id": "HIDDEN"}}
                ]
            },
        }
        for identifier in TASK_IDS
    ]
    (tmp_path / "tasks.json").write_text(json.dumps(tasks))
    (tmp_path / "db.json").write_text("{}")
    (tmp_path / "policy.md").write_text("Policy")
    cases = load_cases(tmp_path)
    assert tuple(case.id for case in cases) == TASK_IDS
    assert all(case.expected_cancellations == ("HIDDEN",) for case in cases)
    assert all("HIDDEN" not in str(case.context) for case in cases)
    original = source_manifest(tmp_path)
    (tmp_path / "policy.md").write_text("Different policy")
    assert original["policy.md"] != source_manifest(tmp_path)["policy.md"]
    tasks[0]["initial_state"] = {"unsupported": True}
    (tmp_path / "tasks.json").write_text(json.dumps(tasks))
    with pytest.raises(ValueError, match="initial-state"):
        load_cases(tmp_path)


def fixture():
    reservation = {
        "reservation_id": "R1",
        "user_id": "U1",
        "created_at": "2024-05-14T15:00:00",
        "cabin": "economy",
        "insurance": "no",
        "flights": [{"flight_number": "F1", "date": "2024-05-16"}],
    }
    flights = {"F1": {"dates": {"2024-05-16": {"status": "available"}}}}
    return reservation, flights


def test_24_hour_boundary_and_no_mutation():
    reservation, flights = fixture()
    before = deepcopy((reservation, flights))
    assert cancellation_facts(reservation, flights)["eligible"]
    assert (reservation, flights) == before
    reservation["created_at"] = "2024-05-14T14:59:59"
    assert not cancellation_facts(reservation, flights)["eligible"]
    reservation["created_at"] = "2024-05-15T15:00:01"
    assert not cancellation_facts(reservation, flights)["eligible"]


@pytest.mark.parametrize("status", ["flying", "landed", "departed", "unknown"])
def test_flown_or_unknown_status_blocks_even_otherwise_refundable_reservation(status):
    reservation, flights = fixture()
    reservation["cabin"] = "business"
    flights["F1"]["dates"]["2024-05-16"]["status"] = status
    assert not cancellation_facts(reservation, flights)["eligible"]


def test_insurance_requires_a_covered_reason_and_active_nonempty_reservation():
    reservation, flights = fixture()
    reservation.update(created_at="2024-05-01T15:00:00", insurance="yes")
    assert not cancellation_facts(reservation, flights)["eligible"]
    assert cancellation_facts(reservation, flights, reason="health")["eligible"]
    assert cancellation_facts(reservation, flights, reason="weather")["eligible"]
    reservation["status"] = "cancelled"
    assert not cancellation_facts(reservation, flights, reason="health")["eligible"]
    reservation["status"] = None
    reservation["flights"] = []
    assert not cancellation_facts(reservation, flights, reason="health")["eligible"]
