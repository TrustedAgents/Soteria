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
