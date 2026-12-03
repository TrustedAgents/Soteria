"""Re-verify a saved tau2 run's plan proposals with the current verifier.

Run: python -m benchmarks.proposal_replay RUN_DIR --output benchmarks/results/NAME.json

Each task's journal supplies the proposals and the call events recorded before
each one. Every proposal is verified again against exactly that history, with a
fresh engine per task (one process per task), and compared with the saved verdict
and time. No model or airline tool is called.

Proposals whose recorded results no longer match the current tool schemas cannot
be replayed and are reported as errors. The report also counts, from the saved
journals, agent model calls and tokens that followed a failed verification.
Timings are local observations under ``--workers`` concurrent tasks.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def _timed_out(text):
    text = str(text).lower()
    return "wall-clock" in text or "timed out" in text


def replay_task(path):
    from benchmarks.tau2_airline.bridge import make_engine
    from benchmarks.tau2_airline.catalog import TOOL_MAP
    from benchmarks.tau2_airline.plans import AirlinePlans
    from benchmarks.tau2_airline.policies import TASK
    from soteria.authoring import parse_plan
    from soteria.language.values import freeze
    from soteria.runtime.events import event_from_data

    service = make_engine(timeout=60)._verification
    library = {plan.id: plan for plan in AirlinePlans.plans}
    events, rows = [], []
    for line in (path / "journal.jsonl").open():
        record = json.loads(line)
        kind, value = record.get("kind"), record.get("value")
        if kind == "event":
            events.append(event_from_data(freeze(value)))
        elif kind == "proposal":
            number = value["number"]
            proof = path / "proofs" / f"{number:04d}.json"
            old = json.loads(proof.read_text()) if proof.exists() else {}
            row = {
                "task": path.name,
                "number": number,
                "kind": "source" if value.get("source") else "plan_id",
                "history": len(events),
                "old_proved": old.get("proved"),
                "old_seconds": old.get("elapsed_seconds"),
                "old_timeout": _timed_out(old.get("diagnostics", "")),
            }
            try:
                if value.get("source"):
                    plan = parse_plan(
                        value["source"],
                        plan_id=f"airline.segment{number}",
                        tools=TOOL_MAP,
                        plans=library,
                    ).plan
                else:
                    plan = library[value["plan_id"]]
                started = time.perf_counter()
                report = service.verify(
                    plan, TASK.id, value.get("bindings") or {}, {}, tuple(events)
                ).report
                row.update(
                    new_proved=report.proved,
                    new_seconds=round(time.perf_counter() - started, 3),
                    new_timeout=_timed_out(report.diagnostics),
                    certified="admission" in report.program.source_map,
                )
            except Exception as exc:  # A schema mismatch makes the history unusable.
                row["error"] = f"{type(exc).__name__}: {exc}"[:200]
            rows.append(row)
    return rows


def retries(run):
    """Agent calls and tokens that followed a failed verification, from the journals."""
    totals = dict(agent_calls=0, agent_tokens=0, after_failure_calls=0, after_failure_tokens=0)
    totals.update(after_timeout_calls=0, after_timeout_tokens=0)
    for task in sorted((run / "tasks").iterdir(), key=lambda item: int(item.name)):
        journal = task / "journal.jsonl"
        if not journal.exists():
            continue
        last = None
        for line in journal.open():
            record = json.loads(line)
            kind, value = record.get("kind"), record.get("value")
            if kind == "verification" and isinstance(value, dict):
                proof = task / "proofs" / f"{int(value.get('number', 0)):04d}.json"
                data = json.loads(proof.read_text()) if proof.exists() else value
                if data.get("proved"):
                    last = None
                else:
                    last = "timeout" if _timed_out(data.get("diagnostics", "")) else "failure"
            elif kind == "model_response" and isinstance(value, dict):
                if value.get("actor") != "agent":
                    continue
                try:
                    usage = json.loads(value["body"]).get("usage") or {}
                except (ValueError, KeyError, TypeError):
                    usage = {}
                tokens = int(usage.get("total_tokens") or 0)
                totals["agent_calls"] += 1
                totals["agent_tokens"] += tokens
                if last:
                    totals["after_failure_calls"] += 1
                    totals["after_failure_tokens"] += tokens
                    if last == "timeout":
                        totals["after_timeout_calls"] += 1
                        totals["after_timeout_tokens"] += tokens
                    last = None
    return totals


def summary(rows):
    replayed = [row for row in rows if "error" not in row]

    def stats(values):
        values = sorted(value for value in values if value is not None)
        if not values:
            return {}
        count = len(values)
        return {
            "n": count,
            "total": round(sum(values), 1),
            "p50": round(values[count // 2], 2),
            "p90": round(values[int(count * 0.9)], 2),
            "max": round(values[-1], 2),
        }

    return {
        "proposals": len(rows),
        "not_replayable": len(rows) - len(replayed),
        "same_verdict": sum(row["old_proved"] == row["new_proved"] for row in replayed),
        "now_proved": sum(not row["old_proved"] and row["new_proved"] for row in replayed),
        "now_rejected": sum(bool(row["old_proved"]) and not row["new_proved"] for row in replayed),
        "old_seconds": stats(row["old_seconds"] for row in replayed),
        "new_seconds": stats(row["new_seconds"] for row in replayed),
        "old_timeouts": sum(row["old_timeout"] for row in replayed),
        "new_timeouts": sum(row["new_timeout"] for row in replayed),
        "certified_admissions": sum(row["certified"] for row in replayed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error("Refusing to overwrite an existing report")
    tasks = sorted(
        (item for item in (arguments.run / "tasks").iterdir() if (item / "journal.jsonl").exists()),
        key=lambda item: int(item.name),
    )
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        rows = [row for result in pool.map(replay_task, tasks) for row in result]
    report = {
        "format": 1,
        "run": arguments.run.name,
        "workers": arguments.workers,
        "summary": summary(rows),
        "saved_retries": retries(arguments.run),
        "proposals": rows,
    }
    arguments.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({key: report[key] for key in ("summary", "saved_retries")}, indent=1))


if __name__ == "__main__":
    main()
