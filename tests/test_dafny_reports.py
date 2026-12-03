import os
import shutil
import subprocess
from dataclasses import replace

import pytest

from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import (
    Assumption,
    Obligation,
    ProofStatus,
    VerificationProgram,
    VerificationReport,
)


def program(source="ghost method VerifyPlan() { assert true; }"):
    return VerificationProgram(source, (Obligation("safety", "policy", "app.rule"),), (), {})


def test_reports_cannot_omit_requested_obligations():
    with pytest.raises(ValueError, match="complete"):
        VerificationReport(program(), "4.10", (), 0)
    assert program().fingerprint != replace(program(), premises={"task": "other"}).fingerprint
    assert (
        program().fingerprint
        != replace(
            program(), assumptions=(Assumption("tool", "app.read", "Result contract"),)
        ).fingerprint
    )


@pytest.mark.parametrize(
    "content",
    [
        "",
        "TestResult.DisplayName,TestResult.Outcome\nVerifyPlan (correctness),Failed\n",
        "TestResult.DisplayName,TestResult.Outcome\nOther (correctness),Passed\n",
    ],
)
def test_success_without_complete_proof_log_is_rejected(tmp_path, content):
    path = tmp_path / "log.csv"
    path.write_text(content)
    with pytest.raises(ValueError):
        DafnyRunner._check_log(path, ("VerifyPlan",))


def test_timeout_is_unknown_not_disproved(monkeypatch):
    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 1)

    monkeypatch.setattr("soteria.verification.dafny.runner._run", run)
    report = DafnyRunner("fake", timeout_seconds=1).verify(program())
    assert report.results[0].status == ProofStatus.UNKNOWN
    assert not report.proved


def test_unavailable_backend_is_an_explicit_error():
    report = DafnyRunner("/does/not/exist").verify(program())
    assert report.results[0].status == ProofStatus.ERROR


def test_actual_backend_success_failure_and_unsupported_coverage():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    runner = DafnyRunner(executable)
    success = runner.verify(program())
    assert success.proved, success.diagnostics
    failure = runner.verify(program("ghost method VerifyPlan() { assert false; }"))
    assert not failure.proved
    assert failure.results[0].status == ProofStatus.UNKNOWN
    unsupported = replace(
        program(),
        obligations=program().obligations
        + (
            Obligation(
                "unformalized", "policy", "app.other", unsupported="No formal specification"
            ),
        ),
    )
    report = runner.verify(unsupported)
    assert [item.status for item in report.results] == [ProofStatus.PROVED, ProofStatus.UNSUPPORTED]
    assert not report.proved


def located_program(source="ghost method VerifyPlan() {\n  assert true;\n  assert false;\n}\n"):
    return VerificationProgram(
        source,
        (
            Obligation("o0", "policy", "app.first", "before_call", lines=(2,)),
            Obligation("o1", "policy", "app.second", "finish", lines=(3,)),
            Obligation("o2", "policy", "app.vacuous", "finish"),
        ),
        (),
        {},
        source_map={
            "assertions": {"2": "start", "3": "generated"},
            "history_assertions": {"9": {"index": 1, "call": "c1", "phase": "after_call"}},
            "states": {
                "start": {
                    "plan": "app.plan",
                    "source_state": "start",
                    "invocation": (),
                    "boundary": "",
                    "span": {"file": "<plan>", "line": 5},
                },
                "generated": {
                    "plan": "app.child",
                    "source_state": "",
                    "invocation": ("call",),
                    "boundary": "ensures",
                    "span": {},
                },
            },
        },
    )


def test_reported_locations_are_attributed_to_the_obligations_asserted_there():
    from soteria.verification.dafny.runner import _failures

    output = (
        "/tmp/x/plan.dfy(3,9): Error: assertion might not hold\n"
        "/tmp/x/plan.dfy(2,2): Related location: this proposition could not be proved\n"
        "/tmp/x/plan.dfy(3,9): Error: assertion might not hold\n"
        "/tmp/x/plan.dfy(1,13): Error: Verification of 'VerifyPlan' timed out after 1 seconds\n"
    )
    failures = _failures(located_program(), output)
    assert [(item.line, item.obligations) for item in failures] == [(3, ("o1",)), (1, ())]
    assert _failures(located_program(), "Dafny program verifier finished") == ()


def test_failures_must_name_manifest_obligations():
    from soteria.verification.reports import Failure, ObligationResult

    program = located_program()
    results = tuple(ObligationResult(item, ProofStatus.UNKNOWN) for item in program.obligations)
    with pytest.raises(ValueError, match="manifest"):
        VerificationReport(program, "4.10", results, 0, failures=(Failure(3, "x", ("absent",)),))
    with pytest.raises(ValueError):
        Failure(0, "x")


def test_failure_diagnostics_name_rule_source_line_and_history_without_duplicates():
    from types import SimpleNamespace

    from soteria.language.values import thaw
    from soteria.verification.reports import Failure, ObligationResult, failure_diagnostics

    program = replace(
        located_program(),
        obligations=located_program().obligations
        + (Obligation("h0", "history_policy", "app.first", "1:after_call", lines=(9,)),),
    )
    results = tuple(ObligationResult(item, ProofStatus.UNKNOWN) for item in program.obligations)
    report = VerificationReport(
        program,
        "4.10",
        results,
        0,
        failures=(
            Failure(2, "assertion might not hold", ("o0",)),
            Failure(2, "assertion might not hold", ("o0",)),
            Failure(3, "assertion might not hold", ("o1",)),
            Failure(9, "assertion might not hold", ("h0",)),
            Failure(1, "timed out"),
        ),
    )
    policies = (
        SimpleNamespace(
            id="app.policy",
            rule="Check before writing.",
            specifications=(
                SimpleNamespace(id="app.first", message=""),
                SimpleNamespace(id="app.second", message="Read back after writing."),
            ),
        ),
    )
    first, second, past, unattributed = thaw(failure_diagnostics(report, policies))
    assert first == {
        "kind": "policy",
        "subject": "app.first",
        "phase": "before_call",
        "rule": "Check before writing.",
        "message": "assertion might not hold",
        "state": "start",
        "plan": "app.plan",
        "source_state": "start",
        "source_line": 5,
    }
    assert second["rule"] == "Read back after writing."
    assert second["boundary"] == "ensures" and "source_line" not in second
    assert (past["history_call"], past["history_index"]) == ("c1", 1)
    assert unattributed == {"kind": "verifier", "generated_line": 1, "message": "timed out"}
    assert failure_diagnostics(replace(report, failures=())) == ()


def test_actual_backend_attributes_a_failure_without_changing_proof_status():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    report = DafnyRunner(executable).verify(located_program())
    assert not report.proved
    assert [(item.line, item.obligations) for item in report.failures] == [(3, ("o1",))]
    # Neither the reported failure nor the unreported obligations change status.
    assert {item.status for item in report.results} == {ProofStatus.UNKNOWN}
    messages = {item.obligation.id: item.message for item in report.results}
    assert "generated line 3" in messages["o1"]
    assert "generated line" not in messages["o0"]
    proved = DafnyRunner(executable).verify(
        located_program("ghost method VerifyPlan() {\n  assert true;\n  assert true;\n}\n")
    )
    assert proved.proved and proved.failures == ()
