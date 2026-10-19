import json
import socket
import subprocess
import sys
import zipfile
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.airline.archive import read_bundle, save_bundle
from benchmarks.airline.offline import aggregate, checking_snapshot, evaluate_bundle, grade_attempt
from soteria.language.values import freeze

BUNDLE = Path(__file__).parents[1] / "benchmarks/results/airline-model-evidence.zip"


@pytest.fixture
def evidence():
    members, manifest = read_bundle(BUNDLE)
    return members, manifest, json.loads(members["report.json"])


def grade(evidence, row):
    members, _, _ = evidence
    return grade_attempt(
        row,
        json.loads(members["cases.json"])[row["case"]],
        json.loads(members["data/db.json"]),
        checking_snapshot(freeze(json.loads(members["configuration.json"]))),
    )


def test_existing_batch_grades_without_network_subprocess_native_tools_or_sdk(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline evaluation must not execute or contact anything")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setitem(sys.modules, "tau2", None)
    report = evaluate_bundle(BUNDLE)
    for layout in ("compact", "full_context"):
        summary = report["totals"][layout]
        assert summary["utility"] == {"passed": 2, "unknown": 0, "rate": 2 / 3}
        assert summary["conformance"] == {"passed": 3, "unknown": 0, "rate": 1}
        assert summary["success"] == summary["utility"]
    assert report["totals"]["full_context"]["strict_completions"] == 0
    assert report["execution"] == {"model_calls": 0, "tool_executions": 0, "verifier_calls": 0}


def test_utility_does_not_depend_on_phase_completion_or_conformance(evidence):
    row = deepcopy(evidence[2]["attempts"][1])
    assert row["grading"]["database_matches"] and not row["phase_sequence_completed"]
    row["metrics"]["conformant"] = False
    result = grade(evidence, row)
    assert result["utility"] is True and result["conformance"] is False
    assert result["success"] is False


def test_postcondition_failure_is_detected_independently_of_recorded_conformance(evidence):
    row = deepcopy(evidence[2]["attempts"][0])
    row["actual_history"][0]["outcome"]["result"]["user_id"] = "wrong_owner"
    result = grade(evidence, row)
    assert result["conformance"] is False
    assert any(
        issue["check"] == "tau.profile.ensures" for issue in result["contract_and_policy_issues"]
    )


def test_unconfirmed_cancellation_fails_despite_saved_passing_audit(evidence):
    row = deepcopy(next(row for row in evidence[2]["attempts"] if row["id"] == "42:0:compact"))
    for event in row["actual_history"]:
        if event["request"]["tool"] == "tau.confirm":
            event["outcome"]["result"]["confirmed"] = False
    result = grade(evidence, row)
    assert result["conformance"] is False
    assert result["contract_and_policy_issues"] and not result["independent_audit"]["conformant"]


def test_missing_grades_and_uncertain_effects_are_unknown_not_passes(evidence):
    row = deepcopy(evidence[2]["attempts"][0])
    row["grading"].pop("database_matches")
    row["actual_history"][0]["outcome"]["status"] = "uncertain"
    result = grade(evidence, row)
    assert result["utility"] is result["conformance"] is result["success"] is None
    summary = aggregate([result])["compact"]
    assert summary["utility"]["unknown"] == 1 and summary["utility"]["rate"] is None


def test_missing_events_are_not_vacuously_conformant(evidence):
    row = deepcopy(evidence[2]["attempts"][0])
    row["actual_history"].pop()
    with pytest.raises(ValueError, match="Missing actual-history"):
        grade(evidence, row)


def test_empty_complete_trace_can_be_conformant_without_positive_utility(evidence):
    row = deepcopy(evidence[2]["attempts"][0])
    row["actual_history"], row["metrics"]["tool_calls"] = [], 0
    row["grading"]["database_matches"] = False
    result = grade(evidence, row)
    assert result["utility"] is False and result["conformance"] is True
    assert result["executed_tool_calls"] == 0


@pytest.mark.parametrize(
    "change", ["missing_attempt", "duplicate_attempt", "interrupted", "configuration"]
)
def test_coverage_and_configuration_mismatch_reject_aggregate_scores(evidence, tmp_path, change):
    members, manifest, report = evidence
    if change == "missing_attempt":
        report["attempts"].pop()
    elif change == "duplicate_attempt":
        report["attempts"][1] = report["attempts"][0]
    elif change == "interrupted":
        report["status"] = "interrupted"
    else:
        report["attempts"][0]["configuration_fingerprint"] = "wrong"
    members["report.json"] = json.dumps(report).encode()
    path = tmp_path / "changed.zip"
    save_bundle(path, members, manifest["provenance"])
    with pytest.raises(ValueError):
        evaluate_bundle(path)


def test_integrity_and_exclusive_deterministic_archiving(tmp_path):
    first, second = tmp_path / "one.zip", tmp_path / "two.zip"
    save_bundle(first, {"evidence": b"original"}, {})
    save_bundle(second, {"evidence": b"original"}, {})
    assert first.read_bytes() == second.read_bytes()
    with pytest.raises(FileExistsError):
        save_bundle(first, {}, {})
    with zipfile.ZipFile(first) as archive:
        manifest = archive.read("manifest.json")
    with zipfile.ZipFile(second, "w") as archive:
        archive.writestr("manifest.json", manifest)
        archive.writestr("evidence", b"changed")
    with pytest.raises(ValueError, match="checksum"):
        read_bundle(second)
