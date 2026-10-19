import os
import signal
import sys
import time
from pathlib import Path

import pytest
from test_dafny_reports import program

from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import ProofStatus


@pytest.mark.skipif(
    not Path("/proc").is_dir(), reason="Process-group lifecycle check uses Linux /proc"
)
def test_timeout_kills_the_solver_descendant_as_well_as_the_verifier(tmp_path):
    executable, pid_file = tmp_path / "fake_dafny", tmp_path / "child.pid"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, subprocess, sys, time\n"
        "if sys.argv[1] == '--version':\n"
        "    print('4.10.0')\n"
        "else:\n"
        "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(100)'])\n"
        f"    pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n"
        "    time.sleep(100)\n"
    )
    executable.chmod(0o700)
    report = DafnyRunner(str(executable), timeout_seconds=1).verify(program())
    assert not report.proved and report.results[0].status == ProofStatus.UNKNOWN
    pid = int(pid_file.read_text())
    status = Path(f"/proc/{pid}/stat")
    deadline = time.monotonic() + 2
    try:
        while status.exists() and time.monotonic() < deadline:
            try:
                if status.read_text().split()[2] == "Z":
                    return  # Killed, awaiting the OS parent's reap.
            except FileNotFoundError:
                return
            time.sleep(0.01)
        assert not status.exists(), "Timed-out verifier left its solver running"
    finally:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
