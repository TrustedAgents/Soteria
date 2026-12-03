"""Regression cases copied from actual Anchor conversational trace artifacts."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.tau2_airline.bridge import make_engine
from benchmarks.tau2_airline.conversational import audit_trace

FIXTURE = Path(__file__).parent / "fixtures" / "tau2_conversational_cases.json"
CASES = json.loads(FIXTURE.read_text())["cases"]


@pytest.fixture(scope="module")
def snapshot():
    return make_engine().snapshot


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_saved_trace_regressions_match_independent_boundary_checker(case, snapshot, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A saved trace audit must not execute a tool, verifier, or network request")

    monkeypatch.setattr("socket.socket", forbidden)
    monkeypatch.setattr("subprocess.Popen", forbidden)
    original = deepcopy(case["trace"])
    score = audit_trace(case["trace"], snapshot, differential=True)
    assert score["saved_trace_conformance"] is case["expected_saved_trace_conformance"]
    assert score["differential_mismatches"] == 0
    assert score["differential_comparisons"] == 2 * len(case["trace"]) + 1
    first_violations = {item["id"]: item["first_index"] for item in score["issues"]}
    assert first_violations.items() >= case["expected_first_violations"].items()
    if case["name"] == "separately_searched_connection":
        assert first_violations == {"tau2.modify_flights_same_origin_dest.spec": 8}
        assert not score["unknown"]
    # Actual failures were omitted by the producer; a passing projection does
    # not establish conformance of the full execution.
    assert score["full_execution_conformance"] is (
        None if case["expected_saved_trace_conformance"] else False
    )
    assert case["trace"] == original


def test_saved_delay_compensation_needs_the_cancellation_and_the_status_observation(snapshot):
    # The saved run paid $50 for a delayed flight and changed nothing: the old
    # entries accepted it, the completed amount rule does not.
    case = next(case for case in CASES if case["name"] == "compensation")
    trace = case["trace"]
    profile = next(row for row in trace if row["action"] == "get_user_details")
    lookup = [row for row in trace if row["action"] == "get_reservation_details"][-1]
    cancelled = {
        "state": lookup["state"],
        "action": "cancel_reservation",
        "inputs": lookup["inputs"],
        "output": {**lookup["output"], "status": "cancelled"},
    }
    # With the cancellation recorded, and the profile read again after the refund,
    # the same certificate conforms.
    repaired = trace[:-1] + [cancelled, profile, trace[-1]]
    score = audit_trace(repaired, snapshot, differential=True)
    amount = "tau2.cert_cancelled_flight_amount.spec"
    assert amount not in {item["id"] for item in score["issues"]}, score["issues"]
    assert score["differential_mismatches"] == 0
    without_status = [row for row in repaired if row["action"] != "get_flight_status"]
    assert len(without_status) < len(repaired)
    score = audit_trace(without_status, snapshot, differential=True)
    assert score["saved_trace_conformance"] is False
    assert score["differential_mismatches"] == 0
    assert amount in {item["id"] for item in score["issues"]}


def test_malformed_return_route_does_not_hide_saved_call_boundary_violation(snapshot):
    case = next(case for case in CASES if case["name"] == "round_trip_wrong_direction")
    assert case["source_conformance"] is True
    score = audit_trace(case["trace"], snapshot)
    route = next(
        item
        for item in score["issues"]
        if item["id"] == "tau2.modify_flights_same_origin_dest.spec"
    )
    assert route["first_index"] == 7
    assert route["first_phase"] == "before_call"
    assert any(item["id"] == "trace.result" for item in score["unknown"])
    assert score["saved_trace_conformance"] is False
