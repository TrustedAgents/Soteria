"""Re-audit archived projections without rewriting or trusting their scores."""

import json
from copy import deepcopy

from test_tau2_airline_policies import OBSERVED, RESERVATION, engine

from benchmarks.tau2_airline.evaluate import audit, legacy_projection
from benchmarks.tau2_airline.normalization import result
from soteria.language.values import thaw
from soteria.runtime.events import (
    CallEvent,
    CallRequest,
    OutcomeStatus,
    ToolOutcome,
    event_data,
    request_data,
)


def journal(*, legacy=False):
    args = {"reservation_id": "R"}
    raw = {**RESERVATION, "flights": OBSERVED}
    request = CallRequest("lookup", "airline.get_reservation_details", args)
    value = result("get_reservation_details", request.arguments, raw)
    event = thaw(event_data(CallEvent(1, request, ToolOutcome(OutcomeStatus.SUCCESS, value))))
    if legacy:
        event["outcome"]["result"] = legacy_projection("get_reservation_details", args, value)
    return [
        {
            "kind": "authorization",
            "value": {"allowed": True, "request": thaw(request_data(request))},
        },
        {
            "kind": "native_call",
            "value": {"id": "lookup", "name": "get_reservation_details", "arguments": args},
        },
        {
            "kind": "native_reply",
            "value": {"id": "lookup", "content": json.dumps(raw), "error": False},
        },
        {"kind": "event", "value": event},
    ]


def test_legacy_reaudit_reconstructs_new_evidence_and_retains_native_host_integrity():
    rows = journal(legacy=True)
    original = deepcopy(rows)
    checked = audit(rows, engine().snapshot, source_projection_version=1)
    assert checked["conformance"] is True, checked
    assert checked["checked_policy_version"] == 3
    assert checked["configuration_fingerprint"] == engine().snapshot.fingerprint
    assert rows == original
    # A legacy migration is explicit, and cannot excuse a changed host field.
    assert audit(rows, engine().snapshot)["conformance"] is False
    rows[-1]["value"]["outcome"]["result"]["flights"][0]["date"] = "2024-05-18"
    assert audit(rows, engine().snapshot, source_projection_version=1)["conformance"] is False


def test_v2_audit_accepts_native_grouped_route_evidence():
    assert audit(journal(), engine().snapshot)["conformance"] is True


def test_legacy_programmatic_reaudit_requires_a_new_output_path(tmp_path):
    import pytest

    from benchmarks.tau2_airline.evaluate import evaluate_attempt

    original = tmp_path / "evaluation.json"
    original.write_text('{"original": true}\n')
    for output in (None, original, tmp_path / "." / "evaluation.json"):
        with pytest.raises(ValueError, match="preserve the original"):
            evaluate_attempt(tmp_path, source_projection_version=1, output=output)
    assert original.read_text() == '{"original": true}\n'


def test_legacy_programmatic_reaudit_writes_separate_report_without_modifying_evidence(tmp_path):
    from benchmarks.tau2_airline.evaluate import evaluate_attempt

    original = tmp_path / "evaluation.json"
    original.write_text('{"original": true}\n')
    history = tmp_path / "journal.jsonl"
    payload = "".join(json.dumps(row) + "\n" for row in journal(legacy=True))
    history.write_text(payload)
    output = tmp_path / "corrected.json"
    score = evaluate_attempt(tmp_path, source_projection_version=1, output=output)
    assert json.loads(output.read_text()) == score
    assert score["conformance"] is True
    assert original.read_text() == '{"original": true}\n'
    assert history.read_text() == payload


def test_write_error_classification_recognizes_only_audited_single_line_rejections():
    from benchmarks.tau2_airline.normalization import error_status

    failed, uncertain = OutcomeStatus.FAILED, OutcomeStatus.UNCERTAIN
    cases = [
        ("update_reservation_flights", "Error: Gift card balance is not enough", failed),
        ("cancel_reservation", "Error: Reservation ZFA04Y not found", failed),
        ("book_reservation", "Error: Not enough seats on flight HAT001", failed),
        (
            "book_reservation",
            "Error: Payment amount does not add up, total price is 300, but paid 1",
            failed,
        ),
        # Raised by the native booking tool after a certificate was consumed.
        ("book_reservation", "Error: 'certificate_7502997'", uncertain),
        ("update_reservation_baggages", "Error: 1 validation error for Payment", uncertain),
        # An audited message of another tool, a missing prefix, extra text, or a
        # second line is not recognized.
        ("cancel_reservation", "Error: Gift card balance is not enough", uncertain),
        ("cancel_reservation", "Reservation ZFA04Y not found", uncertain),
        ("cancel_reservation", "Error: Reservation ZFA04Y not found; partially updated", uncertain),
        ("cancel_reservation", "Error: Reservation Z\nnot found", uncertain),
        ("cancel_reservation", "Error: ", uncertain),
        ("cancel_reservation", {"error": "Reservation ZFA04Y not found"}, uncertain),
        # A read has no effects to be uncertain about.
        ("get_reservation_details", "Error: anything at all", failed),
    ]
    for name, content, expected in cases:
        assert error_status(name, content) == expected, (name, content)


def rejected_write_journal(recorded, *, content="Error: Reservation R not found", databases=None):
    request = CallRequest("cancel", "airline.cancel_reservation", {"reservation_id": "R"})
    event = thaw(event_data(CallEvent(2, request, ToolOutcome(recorded, message=content))))
    rows = journal()
    if databases:
        rows.insert(0, {"kind": "initial_database", "value": databases[0]})
    rows += [
        {
            "kind": "authorization",
            "value": {"allowed": True, "request": thaw(request_data(request))},
        },
        {
            "kind": "native_call",
            "value": {"id": "cancel", "name": "cancel_reservation", "arguments": {"reservation_id": "R"}},
        },
        {"kind": "native_reply", "value": {"id": "cancel", "content": content, "error": True}},
    ]
    if databases:
        rows.append(
            {
                "kind": "database_after_write",
                "value": {"after_call": "cancel", "database": databases[1]},
            }
        )
    return rows + [{"kind": "event", "value": event}]


def notes(score, text):
    return [item for item in score["issues"] + score["unknown"] if text in item]


def test_audit_requires_database_evidence_for_a_write_recorded_as_rejected():
    snapshot = engine().snapshot
    same = ({"reservations": {"R": 1}}, {"reservations": {"R": 1}})
    score = audit(rejected_write_journal(OutcomeStatus.FAILED, databases=same), snapshot)
    assert not notes(score, "write") and not notes(score, "host evidence")

    score = audit(rejected_write_journal(OutcomeStatus.FAILED), snapshot)
    assert notes(score, "rejected write lacks database evidence") and score["conformance"] is not True

    changed = ({"reservations": {"R": 1}}, {"reservations": {"R": 2}})
    score = audit(rejected_write_journal(OutcomeStatus.FAILED, databases=changed), snapshot)
    assert notes(score, "rejected write changed the database") and score["conformance"] is False


def test_audit_keeps_a_conservatively_recorded_write_error_unknown():
    # Journals saved before classification recorded every write error as uncertain.
    score = audit(rejected_write_journal(OutcomeStatus.UNCERTAIN), engine().snapshot)
    assert notes(score, "partial write effects unresolved")
    assert not notes(score, "host evidence") and score["conformance"] is not True


def test_audit_rejects_an_unaudited_write_error_recorded_as_a_plain_failure():
    same = ({"reservations": {}}, {"reservations": {}})
    rows = rejected_write_journal(
        OutcomeStatus.FAILED, content="Error: 'certificate_7502997'", databases=same
    )
    score = audit(rows, engine().snapshot)
    assert notes(score, "host evidence differs from the native reply")
    assert notes(score, "partial write effects unresolved") and score["conformance"] is False
