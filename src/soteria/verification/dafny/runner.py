"""Bounded Dafny execution with conservative, complete obligation accounting."""

import csv
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from soteria.verification.reports import (
    ObligationResult,
    ProofStatus,
    VerificationProgram,
    VerificationReport,
)


class DafnyRunner:
    def __init__(self, executable: str | None = None, *, timeout_seconds: int = 60):
        if type(timeout_seconds) is not int or timeout_seconds < 1:
            raise ValueError("Verification timeout must be a positive integer")
        self.executable = executable or os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
        self.timeout_seconds = timeout_seconds

    def verify(self, program: VerificationProgram) -> VerificationReport:
        start = monotonic()
        version = "unavailable"
        status = ProofStatus.ERROR
        diagnostic = "Dafny executable is unavailable"
        if self.executable:
            try:
                version_result = subprocess.run(
                    [self.executable, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=min(10, self.timeout_seconds),
                )
                version = version_result.stdout.strip()
                if version_result.returncode != 0 or not re.fullmatch(
                    r"4\.10\.\d+(?:\+[^\s]+)?", version
                ):
                    raise ValueError(f"Unsupported Dafny version (tested: 4.10): {version}")
                with TemporaryDirectory(prefix="soteria-dafny-") as directory:
                    source = Path(directory, "plan.dfy")
                    log = Path(directory, "proof.csv")
                    source.write_text(program.source, encoding="utf-8")
                    result = subprocess.run(
                        [
                            self.executable,
                            "verify",
                            str(source),
                            "--cores",
                            "1",
                            "--verification-time-limit",
                            str(self.timeout_seconds),
                            "--allow-warnings",
                            "--log-format",
                            f"csv;LogFileName={log}",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_seconds,
                    )
                    diagnostic = result.stdout + result.stderr
                    if result.returncode == 4:
                        status = ProofStatus.UNKNOWN
                    elif result.returncode == 0:
                        self._check_log(log, program.symbols)
                        status = ProofStatus.PROVED
                    else:
                        status = ProofStatus.ERROR
            except subprocess.TimeoutExpired:
                status = ProofStatus.UNKNOWN
                diagnostic = "Dafny exceeded the wall-clock verification timeout"
            except (OSError, ValueError, csv.Error) as exc:
                diagnostic = f"{type(exc).__name__}: {exc}"
        if len(diagnostic) > 16000:
            diagnostic = diagnostic[:16000] + "\n[diagnostic output truncated]"
        results = tuple(
            ObligationResult(
                item,
                ProofStatus.UNSUPPORTED if item.unsupported else status,
                item.unsupported
                or (
                    (
                        "No modeled path reaches this policy phase; the obligation is vacuous"
                        if item.kind == "policy" and item.phase and not item.lines
                        else "Established by the complete generated verification unit"
                    )
                    if status == ProofStatus.PROVED
                    else "The complete verification unit was not proved; no counterexample was validated"
                ),
            )
            for item in program.obligations
        )
        return VerificationReport(program, version, results, monotonic() - start, diagnostic)

    @staticmethod
    def _check_log(path: Path, symbols: tuple[str, ...]) -> None:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        observed = set()
        for row in rows:
            if row.get("TestResult.Outcome") != "Passed":
                raise ValueError("Dafny returned success without a wholly passing proof log")
            match = re.fullmatch(
                r"(.+) \(correctness\)(?: \(assertion batch \d+\))?",
                row.get("TestResult.DisplayName", ""),
            )
            if match is None:
                raise ValueError("Unrecognized Dafny proof log entry")
            observed.add(match[1])
        if observed != set(symbols):
            raise ValueError("Proof log does not cover the exact expected verification methods")
