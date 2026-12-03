"""Durable local records. Callers supply only public configuration and evidence."""

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from soteria.language.values import thaw


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def proof_record(report):
    return dict(
        proved=report.proved,
        diagnostics=report.diagnostics,
        elapsed_seconds=report.elapsed_seconds,
        backend_version=report.backend_version,
        source=report.program.source,
        premises=thaw(report.program.premises),
        source_map=thaw(report.program.source_map),
        assumptions=[asdict(a) for a in report.program.assumptions],
        symbols=report.program.symbols,
        backend_failures=[asdict(f) for f in report.failures],
        results=[asdict(r) for r in report.results],
    )


class RecordingVerifier:
    """Keep every backend invocation, including failed and time-limited library proofs."""

    def __init__(self, runner, directory):
        self.runner, self.directory = runner, directory

    def limited(self, seconds):
        return RecordingVerifier(self.runner.limited(seconds), self.directory)

    def cache_key(self):
        return self.runner.cache_key()

    def verify(self, program):
        started = now()
        report = self.runner.verify(program)
        write_json(
            self.directory / f"{uuid4().hex}.json",
            dict(
                started=started,
                finished=now(),
                settings=self.cache_key(),
                fingerprint=program.fingerprint,
                **proof_record(report),
            ),
        )
        return report


class Recorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sequence = 0
        self.path = self.directory / "journal.jsonl"
        if self.path.exists():
            raise ValueError("Never overwrite or append to an existing task attempt")

    def __call__(self, kind, value):
        self.sequence += 1
        row = dict(sequence=self.sequence, time=now(), kind=kind, value=value)
        with self.path.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if kind == "checkpoint":
            write_json(self.directory / "checkpoint.json", value)
        elif kind == "verification":
            write_json(self.directory / "proofs" / f"{value['number']:04d}.json", value)
        elif kind in ("initial_database", "database_after_write"):
            snapshot = (
                dict(after_call=None, database=value) if kind == "initial_database" else value
            )
            write_json(self.directory / "database-snapshot.json", snapshot)
            write_json(self.directory / "final_database.json", snapshot["database"])


def read_journal(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def assessed_result(directory):
    """Read a saved outcome with its separately recorded assessment, when present."""
    directory = Path(directory)
    original = json.loads((directory / "result.json").read_text())
    scored = directory / "assessment"
    if not (scored / "result.json").exists():
        return original, directory
    latest = json.loads((scored / "result.json").read_text())
    if error := original.pop("evaluation_error", None):
        original["initial_evaluation_error"] = error
    return original | latest, scored
