"""Offline, token-free utility and scoped conformance from saved observations."""

import json
from pathlib import Path

from soteria import CheckPhase
from soteria.language.values import freeze, thaw
from soteria.runtime.checks import check_outcome, check_policies, check_precondition
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome, event_data

from .bridge import make_engine
from .catalog import RESERVATION, TOOLS, WRITES
from .normalization import arguments, decode_response, result
from .policies import TASK
from .recording import read_journal, write_json


def legacy_projection(name, args, normalized):
    """Reconstruct only the v1 host projection for evidence comparison.

    New policy evaluation always uses the v2 projection rebuilt from native
    replies. In particular, the historical same-query-date bug is never imported
    into current route evidence.
    """
    value = thaw(normalized)
    if TOOLS[name].result == RESERVATION:
        value.pop("itineraries")
    elif name.startswith("search_"):
        value = {
            "routes": [
                {"origin": i["origin"], "destination": i["destination"]}
                for i in value["itineraries"]
            ],
            "flights": [
                {"flight_number": s["flight_number"], "date": args["date"]}
                for i in value["itineraries"]
                for s in i["segments"]
            ],
        }
    return value


def audit(rows, snapshot=None, *, source_projection_version=2):
    """Rebuild typed evidence independently from native wire replies.

    No model, verifier, or native airline tool is called during this audit.
    Historical policy phases and contracts are checked at every actual boundary.
    """
    if source_projection_version not in (1, 2):
        raise ValueError("Unknown native/host projection version")
    snapshot = snapshot or make_engine().snapshot
    calls, replies, recorded, authorized = [], {}, [], {}
    issues, unknown, history = [], [], []
    for row in rows:
        kind, value = row["kind"], row["value"]
        if kind == "native_call":
            calls.append(value)
        elif kind == "native_reply":
            if value["id"] in replies:
                issues.append("Duplicate native reply: " + value["id"])
            replies[value["id"]] = value
        elif kind == "event":
            recorded.append(value)
        elif kind == "authorization" and value["allowed"]:
            authorized[value["request"]["id"]] = value["request"]
    seen = set()
    checked_specs = set()

    def check(checks, index):
        for c in checks:
            checked_specs.add(c.id)
            if c.blocks:
                target = issues if c.status.value == "violated" else unknown
                target.append(f"{index}: {c.id}: {c.status.value}: {c.message}")

    for index, call in enumerate(calls, 1):
        try:
            name, identifier = call["name"], call["id"]
            if identifier in seen:
                issues.append(f"{index}: duplicate native execution {identifier}")
            seen.add(identifier)
            args = arguments(name, call["arguments"])
            request = CallRequest(identifier, "airline." + name, args)
            permission = authorized.get(identifier)
            if (
                permission is None
                or permission["tool"] != request.tool
                or permission["arguments"] != thaw(args)
            ):
                issues.append(f"{index}: native execution lacks matching authorization")
            reply = replies.get(identifier)
            if reply is None:
                unknown.append(f"{index}: native reply missing")
                break
            check((check_precondition(TOOLS[name], args),), index)
            check(
                check_policies(
                    snapshot,
                    TASK.id,
                    freeze({}),
                    tuple(history),
                    CheckPhase.BEFORE_CALL,
                    pending=request,
                ),
                index,
            )
            raw = decode_response(name, reply["content"], error=reply["error"])
            if reply["error"]:
                status = OutcomeStatus.UNCERTAIN if name in WRITES else OutcomeStatus.FAILED
                outcome = ToolOutcome(status, message=str(raw))
                if status == OutcomeStatus.UNCERTAIN:
                    unknown.append(f"{index}: partial write effects unresolved")
            else:
                outcome = ToolOutcome(OutcomeStatus.SUCCESS, result(name, args, raw))
            event = CallEvent(index, request, outcome)
            check(check_outcome(TOOLS[name], args, outcome), index)
            history.append(event)
            check(
                check_policies(
                    snapshot, TASK.id, freeze({}), tuple(history), CheckPhase.AFTER_CALL
                ),
                index,
            )
            # Derivation belongs to the host ticket. Compare actual tool/args and
            # outcome, while independently rechecking all value-based specs.
            native_event = thaw(event_data(event))
            if source_projection_version == 1 and outcome.status == OutcomeStatus.SUCCESS:
                native_event["outcome"]["result"] = legacy_projection(name, args, outcome.result)
            if len(recorded) < index:
                unknown.append(f"{index}: host outcome callback was not recorded")
            else:
                item = recorded[index - 1]
                if item["outcome"] != native_event["outcome"] or any(
                    item["request"][k] != native_event["request"][k]
                    for k in ("id", "tool", "arguments")
                ):
                    issues.append(f"{index}: host evidence differs from the native reply")
        except (ValueError, TypeError, KeyError) as exc:
            unknown.append(f"{index}: evidence could not be checked: {type(exc).__name__}: {exc}")
            break
    if set(replies) - seen or len(recorded) > len(calls):
        issues.append("Unmatched native replies or host events")
    if set(authorized) - seen:
        unknown.append("Authorized call has no saved native execution")
    check(
        check_policies(snapshot, TASK.id, freeze({}), tuple(history), CheckPhase.FINISH), "finish"
    )
    return dict(
        conformance=False if issues else (None if unknown else True),
        source_projection_version=source_projection_version,
        checked_projection_version=2,
        checked_policy_version=2,
        scope="29 formal airline specifications plus tool contracts and native/host evidence agreement",
        natural_language_policy_coverage=False,
        issues=issues,
        unknown=unknown,
        native_calls=len(calls),
        checked_events=len(history),
        checked_specifications=sorted(checked_specs),
    )


def evaluate_attempt(directory, *, source_projection_version=2, output=None):
    directory = Path(directory)
    destination = directory / "evaluation.json" if output is None else Path(output)
    if (
        source_projection_version == 1
        and destination.resolve() == (directory / "evaluation.json").resolve()
    ):
        raise ValueError(
            "Legacy re-audits require a new output path to preserve the original evaluation"
        )
    rows = list(read_journal(directory / "journal.jsonl"))
    score = audit(rows, source_projection_version=source_projection_version)
    final = directory / "final_database.json"
    golden = directory / "golden_database.json"
    utility = None
    if final.exists() and golden.exists():
        utility = json.loads(final.read_text()) == json.loads(golden.read_text())
    saved_snapshot = directory / "database-snapshot.json"
    if saved_snapshot.exists():
        writes = [
            r["value"]["id"]
            for r in rows
            if r["kind"] == "native_call" and r["value"]["name"] in WRITES
        ]
        last_write = writes[-1] if writes else None
        if json.loads(saved_snapshot.read_text())["after_call"] != last_write:
            utility = None
            score["unknown"].append("Database snapshot predates the last attempted write")
    score.update(
        utility=utility,
        utility_basis="actual final database equals native golden final database",
        success=(utility and score["conformance"])
        if utility is not None and score["conformance"] is not None
        else None,
    )
    write_json(destination, score)
    return score


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--source-projection-version", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--output", type=Path, help="New report path; preserve original evaluation.json"
    )
    args = parser.parse_args()
    if args.source_projection_version == 1 and args.output is None:
        parser.error("Legacy re-audits require --output to preserve the original evaluation")
    print(
        json.dumps(
            evaluate_attempt(
                args.attempt,
                source_projection_version=args.source_projection_version,
                output=args.output,
            ),
            indent=2,
        )
    )
