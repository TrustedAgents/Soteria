"""What happened in one saved attempt, in order, with the verifier and the monitor in view.

Reads a task's journal only. The timeline shows each proposed plan and its
verdict, the feedback the planner received, each call with the monitor's
decision and the tool's outcome, and the worklist the planner was shown. The
summary counts what bears on two questions: how proposals fared and were
repaired, and whether calls were allowed, blocked or failed.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from .catalog import WRITES
from .recording import read_journal


def short(value, limit=160):
    text = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def blamed(failure):
    return failure.get("subject", "?").removeprefix("tau2.").removesuffix(".spec")


def review(directory, *, sources=True):
    """``(lines, summary)`` for the attempt saved in ``directory``."""
    lines, worklist = [], None
    proposals, calls, by_id = [], [], {}
    decision_errors = []
    chain, chains = None, []  # A chain: consecutive proposals from a rejection on.

    def close(outcome):
        nonlocal chain
        if chain:
            chains.append(dict(attempts=chain["attempts"], outcome=outcome, rules=chain["rules"]))
        chain = None

    for row in read_journal(Path(directory) / "journal.jsonl"):
        kind, value = row["kind"], row["value"]
        if kind == "conversation":
            close("message to the customer" if value["role"] == "assistant" else "customer spoke")
            lines.append(f"{value['role'].upper()}: {short(value['content'], 220)}")
        elif kind == "model_request" and value["actor"] == "agent":
            try:
                shown = json.loads(value["request"]["messages"][1]["content"])["worklist"]
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            state = dict(
                coverage=shown.get("coverage"),
                actions=[a.get("tool") or a.get("kind") or a.get("id") for a in shown["actions"]],
                finish_allowed=shown.get("finish_allowed"),
                halted=shown.get("halted"),
                issue=shown.get("issue"),
            )
            if state != worklist:
                worklist = state
                lines.append(f"  worklist shown: {short(state, 260)}")
        elif kind == "proposal":
            item = dict(
                number=value["number"],
                plan_id=value.get("plan_id"),
                source=value.get("source"),
                proved=None,
            )
            proposals.append(item)
            if item["plan_id"]:
                lines.append(
                    f"PROPOSE #{item['number']}: {item['plan_id']} {short(value['bindings'], 200)}"
                )
            else:
                lines.append(f"PROPOSE #{item['number']}: segment")
                if sources:
                    lines += ["    | " + text for text in (item["source"] or "").splitlines()]
        elif kind == "verification":
            item = next(p for p in proposals if p["number"] == value["number"])
            failures = value.get("failures") or []
            seconds = value.get("wall_seconds") or value.get("elapsed_seconds") or 0.0
            item.update(
                proved=bool(value["proved"]),
                seconds=seconds,
                rules=[blamed(f) for f in failures],
                timeout="timed out" in (value.get("diagnostics") or "").lower(),
            )
            if value["proved"]:
                lines.append(f"  VERIFIED #{value['number']} in {seconds:.1f} s")
                if chain:
                    chain["attempts"] += 1
                    close("proved")
            else:
                lines.append(f"  REJECTED #{value['number']} in {seconds:.1f} s")
                for failure in failures[:8]:
                    lines.append(
                        f"    - {blamed(failure)} at line {failure.get('source_line')}: "
                        f"{short(failure.get('rule') or failure.get('message'), 200)}"
                    )
                if not failures:
                    lines.append(f"    - no rule named: {short(value.get('diagnostics'), 300)}")
                chain = chain or dict(attempts=0, rules=[])
                chain["attempts"] += 1
                chain["rules"] += item["rules"] or ["(none named)"]
        elif kind == "decision_error":
            decision_errors.append(value["error"])
            lines.append(f"  INVALID DECISION: {short(value['error'], 260)}")
        elif kind == "authorization":
            request = value["request"]
            call = dict(
                tool=request["tool"].removeprefix("airline."),
                allowed=value["allowed"],
                checks=value["checks"],
                status=None,
            )
            calls.append(call)
            by_id[request["id"]] = call
            verdict = "allowed" if value["allowed"] else "BLOCKED " + short(value["checks"], 300)
            lines.append(f"CALL {call['tool']}({short(request['arguments'], 160)}): {verdict}")
            close("a call was made")
        elif kind == "event":
            call = by_id.get(value["request"]["id"])
            status = value["outcome"]["status"]
            if call is not None:
                call["status"] = status
            if status != "success":
                lines.append(f"  -> {status}: {short(value['outcome'].get('message'), 240)}")
    close("attempt ended")
    result_path = Path(directory) / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    if result.get("error"):
        lines.append(f"ENDED WITH {result.get('error_type')}: {short(result['error'], 300)}")
    decided = [p for p in proposals if p["proved"] is not None]
    rejected = [p for p in decided if not p["proved"]]
    summary = dict(
        proposals=len(proposals),
        proved=sum(p["proved"] for p in decided),
        rejected=len(rejected),
        not_parsed=len(proposals) - len(decided),
        library_proposals=sum(1 for p in proposals if p["plan_id"]),
        rejected_rules=dict(Counter(rule for p in rejected for rule in p["rules"])),
        rejected_without_named_rule=sum(1 for p in rejected if not p["rules"]),
        timeouts=sum(1 for p in rejected if p["timeout"]),
        verification_seconds=dict(
            total=round(sum(p["seconds"] for p in decided), 1),
            largest=round(max((p["seconds"] for p in decided), default=0.0), 1),
        ),
        repair_chains=chains,
        invalid_decisions=len(decision_errors),
        calls=len(calls),
        writes=sum(1 for c in calls if c["tool"] in WRITES),
        blocked_by_monitor=[c["tool"] for c in calls if not c["allowed"]],
        calls_not_successful=[(c["tool"], c["status"]) for c in calls if c["status"] != "success"],
        ended=result.get("termination_reason") or result.get("error_type") or result.get("status"),
    )
    return lines, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path, help="a task directory of a run")
    parser.add_argument("--no-sources", action="store_true", help="leave out plan sources")
    args = parser.parse_args()
    lines, summary = review(args.attempt, sources=not args.no_sources)
    print("\n".join(lines))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
