"""Durable local records. Callers supply only public configuration and evidence."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path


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
