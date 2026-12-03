"""Compatibility and evidence boundaries for saved conversational projections."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest
from test_tau2_airline_policies import OBSERVED, RESERVATION, engine

from benchmarks.tau2_airline.conversational import (
    audit_trace,
    evaluate_corpus,
    evaluate_file,
)


@pytest.fixture(scope="module")
def snapshot():
    return engine().snapshot


def row(name, args, output):
    return dict(state="exec", action=name, inputs=list(map(list, args.items())), output=output)


def reservation():
    return {**deepcopy(RESERVATION), "flights": deepcopy(OBSERVED), "status": None}


def lookup():
    return row("get_reservation_details", {"reservation_id": "R"}, reservation())


def test_legacy_tags_full_flight_helpers_and_numeric_calculate_are_compatible(snapshot):
    first = lookup()
    first["output"]["__type__"] = "Reservation"
    first["output"]["passengers"][0]["__type__"] = "Passenger"
    flights = [{**OBSERVED[0], "price": 100, "__type__": "ReservationFlight"}]
    trace = [
        first,
        row("check_no_flown", {"flights": flights}, True),
        row("calculate", {"expression": "1+1"}, 2.0),
        row(
            "cancel_reservation", {"reservation_id": "R"}, {**reservation(), "status": "cancelled"}
        ),
    ]
    before = deepcopy(trace)
    score = audit_trace(trace, snapshot, differential=True)
    assert score["conformance"] is True, score
    assert score["full_execution_conformance"] is None
    assert score["differential_comparisons"] == 9
    assert score["differential_mismatches"] == 0
    assert len(score["checked_specifications"]) == 22
    assert trace == before


def test_invalid_output_cannot_hide_before_call_violation(snapshot):
    score = audit_trace(
        [row("cancel_reservation", {"reservation_id": "R"}, {"broken": True})],
        snapshot,
        differential=True,
    )
    assert score["conformance"] is False
    assert score["full_execution_conformance"] is False
    assert any(
        issue["id"] == "tau2.cancel_no_flown_segments.spec"
        and issue["first_index"] == 1
        and issue["first_phase"] == "before_call"
        for issue in score["issues"]
    )
    assert score["unknown"]
    assert score["policy_events"] == 1
    assert score["differential_mismatches"] == 0


def test_invalid_output_is_not_recast_as_failed_and_later_results_cannot_erase_it(snapshot):
    trace = [lookup(), row("calculate", {"expression": "1"}, None), lookup()]
    score = audit_trace(trace, snapshot, differential=True)
    assert score["conformance"] is None
    assert score["normalized_results"] == 2
    assert score["policy_events"] == 3
    assert any("unrepresentable result" in item["message"] for item in score["unknown"])
    assert score["differential_mismatches"] == 0


@pytest.mark.parametrize(
    "trace",
    [
        None,
        {},
        [{"action": "nonexistent", "inputs": [], "output": 1}],
        [
            {
                "action": "calculate",
                "inputs": [["expression", "1"], ["expression", "2"]],
                "output": 1,
            }
        ],
        [{"action": "calculate", "inputs": {"expression": "1"}, "output": 1}],
        [row("calculate", {"expression": "1"}, float("nan"))],
        [row("calculate", {"expression": "1"}, float("inf"))],
        [row("get_user_details", {"user_id": "U"}, {"error": "failed"})],
    ],
)
def test_unrepresentable_evidence_is_unknown_instead_of_vacuously_conformant(snapshot, trace):
    score = audit_trace(trace, snapshot, differential=True)
    assert score["conformance"] is None
    assert score["unknown"]
    assert score["full_execution_conformance"] is None
    assert score["differential_mismatches"] == 0


def test_missing_output_and_malformed_arguments_do_not_hide_independent_preconditions(snapshot):
    missing_output = row("check_no_flown", {"flights": []}, None)
    del missing_output["output"]
    score = audit_trace(
        [row("unrecognized", {}, None), missing_output], snapshot, differential=True
    )
    assert score["conformance"] is False
    assert any(issue["id"] == "airline.check_no_flown.requires" for issue in score["issues"])


@pytest.mark.parametrize(
    "methods", [None, [], {"G": {"source": "gift_card", "amount": "not-money"}}]
)
def test_malformed_saved_payment_methods_are_unknown_without_aborting_audit(snapshot, methods):
    output = {
        "user_id": "U",
        "membership": "regular",
        "reservations": [],
        "payment_methods": methods,
    }
    score = audit_trace(
        [row("get_user_details", {"user_id": "U"}, output)], snapshot, differential=True
    )
    assert score["saved_trace_conformance"] is None
    assert any(item["id"] == "trace.result" for item in score["unknown"])
    assert score["differential_mismatches"] == 0


def test_differential_disagreement_is_reported_as_unknown(snapshot, monkeypatch):
    monkeypatch.setattr("benchmarks.tau2_airline.conversational.check_policies", lambda *a, **k: ())
    score = audit_trace([], snapshot, differential=True)
    assert score["conformance"] is None
    assert score["differential_mismatches"] == 1


def test_finish_differential_mode_preserves_every_incremental_boundary(snapshot):
    trace = [lookup(), row("calculate", {"expression": "1+1"}, 2.0)]
    full = audit_trace(trace, snapshot, differential=True)
    finish = audit_trace(trace, snapshot, differential="finish")
    assert finish["differential_scope"] == "finish"
    assert finish["differential_comparisons"] == 1
    assert finish["checked_boundaries"] == full["checked_boundaries"] == 5
    assert finish["issues"] == full["issues"] == []
    assert finish["unknown"] == full["unknown"] == []
    assert finish["saved_trace_conformance"] is True


def document(runs, *, list_layout=False):
    tasks = [{"task_id": "7", **runs[0]}] if list_layout else {"7": {"runs": runs}}
    return {"config": {"baseline": "example"}, "summary": {"recorded": True}, "task_results": tasks}


def test_file_supports_legacy_flat_list_layout_and_keeps_original_grade(tmp_path, snapshot):
    source = tmp_path / "flat.json"
    source.write_text(
        json.dumps(document([{"trace": [lookup()], "conformance": False}], list_layout=True))
    )
    score = evaluate_file(source, snapshot, differential=True)
    assert score["summary"]["runs"] == 1
    assert score["runs"][0]["task_id"] == "7"
    assert score["runs"][0]["conformance"] is True
    assert score["runs"][0]["recorded"]["conformance"] is False
    assert score["summary"]["recorded_false_now_true"] == 1


def test_count_mismatch_precludes_saved_trace_pass(tmp_path, snapshot):
    source = tmp_path / "counts.json"
    source.write_text(json.dumps(document([{"trace": [], "tool_calls": 1}])))
    score = evaluate_file(source, snapshot)
    assert score["runs"][0]["conformance"] is None
    assert score["runs"][0]["unknown"][0]["id"] == "trace.count"


def test_corpus_checks_every_run_preserves_sources_and_keeps_backups_separate(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    source = sources / "run.json"
    source.write_text(
        json.dumps(
            document(
                [
                    {"trace": [lookup()], "conformance": True, "run_index": 0},
                    {
                        "trace": [
                            row("cancel_reservation", {"reservation_id": "R"}, reservation())
                        ],
                        "conformance": False,
                        "run_index": 1,
                    },
                ]
            )
        )
    )
    backup = sources / "run.json.orig"
    backup.write_text(json.dumps(document([{"trace": [], "conformance": True}])))
    original = source.read_bytes(), backup.read_bytes()
    output = tmp_path / "audits" / "report.json"
    score = evaluate_corpus(sources, output, differential=True, backups=[backup])
    assert score["summary"]["runs"] == 2
    assert score["summary"]["conformant"] == 1
    assert score["summary"]["violated"] == 1
    assert score["supplemental_backups"][0]["summary"]["runs"] == 1
    assert score["files"][0]["sha256"] == hashlib.sha256(original[0]).hexdigest()
    assert source.read_bytes() == original[0] and backup.read_bytes() == original[1]
    assert json.loads(output.read_text()) == score
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        evaluate_corpus(sources, output)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        evaluate_corpus(sources, source)


def test_corpus_does_not_publish_mismatched_evaluator_source_fingerprint(tmp_path, monkeypatch):
    import benchmarks.tau2_airline.conversational as adapter

    source = tmp_path / "source.json"
    source.write_text(json.dumps(document([{"trace": [], "conformance": True}])))
    output = tmp_path / "report.json"
    evaluator = Path(adapter.__file__).resolve()
    read_bytes = Path.read_bytes
    reads = 0

    def changed_source(path):
        nonlocal reads
        content = read_bytes(path)
        if path == evaluator:
            reads += 1
            if reads > 1:
                return content + b"\n# Changed during evaluation\n"
        return content

    monkeypatch.setattr(Path, "read_bytes", changed_source)
    with pytest.raises(ValueError, match="Evaluator source changed"):
        evaluate_corpus(source, output)
    assert not output.exists()
