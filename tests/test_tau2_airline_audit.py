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
    assert checked["checked_policy_version"] == 2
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
