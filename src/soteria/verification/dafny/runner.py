"""Bounded Dafny execution with conservative, complete obligation accounting."""

import csv
import os
import re
import shutil
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

from soteria.verification.reports import (
    Failure,
    ObligationResult,
    ProofStatus,
    VerificationProgram,
    VerificationReport,
)


def _run(command, timeout):
    """Bound the verifier and its solver process group, including pipe cleanup."""
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=os.name == "posix",
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except BaseException:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            # Do not wait indefinitely if an unrelated descendant retained a pipe.
            process.stdout.close()
            process.stderr.close()
            process.wait(timeout=1)
        raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


_ERROR = re.compile(r"plan\.dfy\((\d+),\d+\): Error: ([^\n]*)")


def _failures(program: VerificationProgram, output: str) -> tuple[Failure, ...]:
    """Attribute reported error locations to the obligations asserted on those lines."""
    by_line: dict[int, list[str]] = {}
    for item in program.obligations:
        for line in item.lines:
            by_line.setdefault(line, []).append(item.id)
    failures = {}
    for match in _ERROR.finditer(output):
        line, message = int(match[1]), match[2].strip()
        failures.setdefault((line, message), Failure(line, message, tuple(by_line.get(line, ()))))
    return tuple(failures.values())


_VERSIONS: dict[tuple, str] = {}
_VERSIONS_LOCK = Lock()


# Parts of one proof checked at once. Only a proof with split points has parts, and
# beyond four the measured time no longer falls.
DEFAULT_CORES = min(4, os.cpu_count() or 1)


class DafnyRunner:
    def __init__(
        self,
        executable: str | None = None,
        *,
        timeout_seconds: int = 60,
        cores: int = DEFAULT_CORES,
    ):
        if type(timeout_seconds) is not int or timeout_seconds < 1:
            raise ValueError("Verification timeout must be a positive integer")
        if type(cores) is not int or cores < 1:
            raise ValueError("The number of cores must be a positive integer")
        self.executable = executable or os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
        self.timeout_seconds = timeout_seconds
        self.cores = cores

    def limited(self, seconds: int) -> "DafnyRunner":
        """The same verifier with a time limit of at most ``seconds``."""
        if self.timeout_seconds <= seconds:
            return self
        return DafnyRunner(self.executable, timeout_seconds=seconds, cores=self.cores)

    def _version(self) -> str:
        """The supported version string, checked once per executable identity.

        The identity is the path plus file metadata, so a replaced executable is
        checked again. Only a supported version is cached.
        """
        identity = self.cache_key()
        key = identity["executable"], identity["executable_identity"]
        if key[1] is not None:
            with _VERSIONS_LOCK:
                cached = _VERSIONS.get(key)
            if cached is not None:
                return cached
        result = _run([self.executable, "--version"], timeout=min(10, self.timeout_seconds))
        version = result.stdout.strip()
        if result.returncode != 0 or not re.fullmatch(r"4\.10\.\d+(?:\+[^\s]+)?", version):
            raise ValueError(f"Unsupported Dafny version (tested: 4.10): {version}")
        if key[1] is not None:
            with _VERSIONS_LOCK:
                _VERSIONS[key] = version
        return version

    def cache_key(self):
        """Trusted execution settings that affect retry and cache behavior."""
        try:
            stat = os.stat(self.executable) if self.executable else None
        except OSError:
            stat = None
        return {
            "executable": self.executable,
            "timeout_seconds": self.timeout_seconds,
            "cores": self.cores,
            "executable_identity": None
            if stat is None
            else (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
        }

    def verify(self, program: VerificationProgram) -> VerificationReport:
        start = monotonic()
        version = "unavailable"
        status = ProofStatus.ERROR
        diagnostic = "Dafny executable is unavailable"
        failures: tuple[Failure, ...] = ()
        if self.executable:
            try:
                version = self._version()
                with TemporaryDirectory(prefix="soteria-dafny-") as directory:
                    source = Path(directory, "plan.dfy")
                    log = Path(directory, "proof.csv")
                    source.write_text(program.source, encoding="utf-8")
                    result = _run(
                        [
                            self.executable,
                            "verify",
                            str(source),
                            "--cores",
                            str(self.cores),
                            "--verification-time-limit",
                            str(self.timeout_seconds),
                            "--allow-warnings",
                            "--log-format",
                            f"csv;LogFileName={log}",
                        ],
                        timeout=self.timeout_seconds,
                    )
                    diagnostic = result.stdout + result.stderr
                    if result.returncode == 4:
                        status = ProofStatus.UNKNOWN
                        failures = _failures(program, diagnostic)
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
        # Attribution refines the message only. A reported failure is not a
        # validated counterexample, and silence about an obligation is not a proof.
        reported = {
            identifier: failure.line for failure in failures for identifier in failure.obligations
        }

        def message(item):
            if item.unsupported:
                return item.unsupported
            if item.id in reported:
                return (
                    "The verifier could not prove this assertion (generated line "
                    f"{reported[item.id]}); no counterexample was validated"
                )
            if status != ProofStatus.PROVED:
                return (
                    "The complete verification unit was not proved; "
                    "no counterexample was validated"
                )
            if item.skipped:
                return f"Not applicable: {item.skipped}"
            if item.kind == "policy" and item.phase and not item.lines:
                return "No modeled path reaches this policy phase; the obligation is vacuous"
            if item.kind.startswith("history_") and not item.lines:
                return "Satisfied by the recorded trace, checked during generation"
            return "Established by the complete generated verification unit"

        results = tuple(
            ObligationResult(
                item, ProofStatus.UNSUPPORTED if item.unsupported else status, message(item)
            )
            for item in program.obligations
        )
        return VerificationReport(
            program, version, results, monotonic() - start, diagnostic, failures
        )

    @staticmethod
    def _check_log(path: Path, symbols: tuple[str, ...]) -> None:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        observed = set()
        for row in rows:
            if row.get("TestResult.Outcome") != "Passed":
                raise ValueError("Dafny returned success without a wholly passing proof log")
            match = re.fullmatch(
                r"(.+) \((?:correctness|well-formedness)\)(?: \(assertion batch \d+\))?",
                row.get("TestResult.DisplayName", ""),
            )
            if match is None:
                raise ValueError("Unrecognized Dafny proof log entry")
            observed.add(match[1])
        if observed != set(symbols):
            raise ValueError("Proof log does not cover the exact expected verification methods")
