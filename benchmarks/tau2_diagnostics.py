"""Index proof and enforcement evidence from a partitioned native τ² run."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from benchmarks.tau2_airline.bridge import make_engine
from benchmarks.tau2_airline.recording import assessed_result
from benchmarks.tau2_domains import domain
from soteria import CheckPhase
from soteria.language.values import freeze
from soteria.runtime.checks import check_policies
from soteria.runtime.events import event_from_data


def read(path):
    return json.loads(path.read_text())


def required_failures(checks):
    return [c["id"] for c in checks if c["required_now"] and c["status"] != "satisfied"]


def certificates(worker):
    files = {}
    for path in sorted((worker / "backend-proofs").glob("*.json")):
        proof = read(path)
        if proof["proved"]:
            files[proof["fingerprint"]] = str(path.relative_to(worker))
    return files


def inspect_task(folder, proofs, snapshot, spec):
    result, assessment = assessed_result(folder)
    evaluation = read(assessment / "evaluation.json")
    golden = read(assessment / "golden_database.json")
    final = read(folder / "final_database.json")
    counts = Counter()
    statuses = {"before": Counter(), "after": Counter()}
    timeline = defaultdict(dict)
    proposals = {}
    outcomes = []
    rejected = []
    models = defaultdict(set)
    errors = []
    calls = []
    requests = set()
    responses = set()
    history = []
    last_database = None
    captured_writes = []

    def expect(ok, message):
        if not ok:
            errors.append(message)

    with (folder / "journal.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            kind, value, pos = row["kind"], row["value"], row["sequence"]
            counts[kind] += 1
            if kind == "initial_database":
                change_expected = value != golden
                state_changed = value != final
                last_database = value
            elif kind == "database_after_write":
                captured_writes.append(value["after_call"])
                last_database = value["database"]
            elif kind == "model_request":
                requests.add(value["number"])
            elif kind == "model_response":
                responses.add(value["number"])
                if value["status"] == 200:
                    decoded = json.loads(value["body"])
                    models[value["actor"]].add(decoded["model"])
                    if value["actor"] == "agent":
                        try:
                            choice = json.loads(decoded["choices"][0]["message"]["content"])
                        except (TypeError, ValueError):
                            choice = None
                        if isinstance(choice, dict):
                            for key in ("retrieve", "rank"):
                                if key in choice:
                                    counts["used_" + key] += 1
            elif kind == "model_error":
                responses.add(value["number"])
            elif kind == "proposal":
                proposals[value["number"]] = value
            elif kind == "verification":
                proposal = proposals[value["number"]]
                source_map = value["source_map"]
                admission = source_map.get("admission", {})
                summaries = source_map.get("summaries", [])
                refs = {s["plan"]: s["certificate"] for s in summaries}
                if admission.get("kind") == "certified_library_plan":
                    refs[proposal["plan_id"]] = admission["certificate"]
                for fingerprint in refs.values():
                    expect(
                        fingerprint in proofs,
                        f"Missing backend certificate at line {pos}: {fingerprint}",
                    )
                outcomes.append(
                    dict(
                        number=value["number"],
                        line=pos,
                        plan=proposal["plan_id"],
                        proved=value["proved"],
                        certificate_admission=bool(admission),
                        child_plans=[s["plan"] for s in summaries],
                        backend_certificates={plan: proofs.get(fp) for plan, fp in refs.items()},
                        wall_seconds=value["wall_seconds"],
                        failures=value["failures"],
                        obligation_status=dict(Counter(r["status"] for r in value["results"])),
                        diagnostic_tail=value["diagnostics"][-550:] if not value["proved"] else "",
                    )
                )
            elif kind == "authorization":
                call = timeline[value["request"]["id"]]
                expect("authorization" not in call, f"Duplicate authorization at {pos}")
                call["authorization"] = pos
                call["allowed"] = value["allowed"]
                statuses["before"].update(c["status"] for c in value["all_checks"])
                bad = required_failures(value["all_checks"])
                expect(value["allowed"] == (not bad), f"Authorization verdict vs checks at {pos}")
                if not value["allowed"]:
                    rejected.append(dict(tool=value["request"]["tool"], line=pos, reason=bad))
            elif kind in ("native_call", "native_reply", "native_result", "after_call_checks"):
                call = timeline[value["id"]]
                expect(kind not in call, f"Duplicate {kind} at {pos}")
                call[kind] = pos
                if kind == "native_call":
                    call["name"] = value["name"]
                if kind == "after_call_checks":
                    statuses["after"].update(c["status"] for c in value["checks"])
                    if bad := required_failures(value["checks"]):
                        call["after_blockers"] = bad
            elif kind == "event":
                history.append(event_from_data(freeze(value)))
                timeline[value["request"]["id"]].update(
                    event=pos, outcome=value["outcome"]["status"]
                )
            elif kind == "records_check" and value.get("found"):
                counts["records_check_found"] += 1
            elif kind == "message_review" and value["changed"]:
                counts["message_review_changed"] += 1
    for identifier, call in timeline.items():
        if call.get("allowed") is False:
            expect("native_call" not in call, f"Blocked call executed: {identifier}")
            continue
        order = [
            call.get(k)
            for k in (
                "authorization",
                "native_call",
                "native_reply",
                "native_result",
                "event",
                "after_call_checks",
            )
        ]
        expect(
            all(i is not None for i in order) and order == sorted(order),
            f"Incomplete or unordered call: {identifier}",
        )
        calls.append(dict(id=identifier, **call))
    expect(requests == responses, "Unmatched provider request/response")
    expect(
        captured_writes == [c["id"] for c in calls if c["name"] in spec.writes],
        "Write attempts and database snapshots differ",
    )
    expect(last_database == final, "Last observed database differs from final state")
    expect((golden == final) == evaluation["utility"], "Final database vs scored DB mismatch")
    expect(
        counts["native_call"] == evaluation["checked_events"],
        "Actual vs re-audited event count differs",
    )
    expect(evaluation == result["evaluation"], "Evaluation files disagree")
    if result.get("evaluation_error"):
        errors.append(result["evaluation_error"])
    expect(
        snapshot.fingerprint == evaluation["configuration_fingerprint"], "Policy snapshot mismatch"
    )
    finish = check_policies(snapshot, spec.task.id, freeze({}), tuple(history), CheckPhase.FINISH)
    simulation = folder / "simulation.json"
    native = (read(simulation).get("reward_info") or {}) if simulation.exists() else {}
    if (assessment / "native_reward.json").exists():
        native = read(assessment / "native_reward.json")
    return dict(
        task_id=folder.name,
        native_evaluation_error=result.get("native_evaluation_error"),
        native_assertions=native.get("nl_assertions"),
        native_reward_breakdown=native.get("reward_breakdown"),
        worker=folder.resolve().parents[1].name,
        utility=evaluation["success"],
        conformance=evaluation["conformance"],
        db_match=evaluation["utility"],
        expected_state_change=change_expected,
        actual_state_change=state_changed,
        native_reward=result.get("native_reward"),
        native_communication=native.get("communicate_checks"),
        termination=result.get("termination_reason"),
        error=result.get("error_type"),
        error_detail=result.get("error"),
        audit_issues=evaluation["issues"],
        audit_unknown=evaluation["unknown"],
        online_checks=statuses,
        offline_finish_checks=[asdict(c) for c in finish],
        proof_reports=outcomes,
        proposals_without_proof=sorted(set(proposals) - {p["number"] for p in outcomes}),
        monitor_rejections=rejected,
        native_calls=calls,
        write_calls=[c for c in calls if c.get("name") in spec.writes],
        counts=counts,
        models={a: sorted(v) for a, v in models.items()},
        tokens=result["usage"]["total_tokens"],
        capture_errors=errors,
    )


def summarize(tasks):
    proofs = [p for task in tasks for p in task["proof_reports"]]
    calls = [c for task in tasks for c in task["native_calls"]]
    checks = {}
    for phase in ("before", "after"):
        statuses = Counter()
        for task in tasks:
            statuses.update(task["online_checks"][phase])
        checks[phase] = statuses
    counts = Counter()
    for task in tasks:
        counts.update(task["counts"])
    resolution = Counter()
    for proof in proofs:
        if proof["certificate_admission"]:
            method = "direct_certificate"
        elif proof["child_plans"]:
            method = "parent_with_child_certificates"
        else:
            method = "other_verification"
        resolution[(method, proof["proved"])] += 1
    state_change = {}
    for expected, group in ((True, "change_expected"), (False, "no_change_expected")):
        selected = [t for t in tasks if t["expected_state_change"] == expected]
        state_change[group] = dict(
            tasks=len(selected), passes=sum(t["utility"] is True for t in selected)
        )
    return dict(
        task_count=len(tasks),
        pass_by_expected_database_change=state_change,
        journal_counts=counts,
        proof_reports_by_method=[
            dict(method=method, proved=proved, count=count)
            for (method, proved), count in sorted(resolution.items())
        ],
        unproved_subjects=Counter(
            subject
            for p in proofs
            if not p["proved"]
            for subject in {f.get("subject") or f.get("kind") for f in p["failures"]}
        ),
        monitor_checks=checks,
        blocked_rules=Counter(
            rule for t in tasks for r in t["monitor_rejections"] for rule in r["reason"]
        ),
        native_calls_by_tool=Counter(c.get("name") for c in calls),
        native_outcomes=Counter(c.get("outcome") for c in calls),
        post_call_blockers=Counter(rule for c in calls for rule in c.get("after_blockers", [])),
        capture_discrepancies=sum(len(t["capture_errors"]) for t in tasks),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    workers = sorted((args.run / "workers").iterdir())
    certs = {w.name: certificates(w) for w in workers}
    domain_name = read(args.run / "configuration.json").get("domain", "airline")
    spec = domain(domain_name)
    snapshot = make_engine(domain_name=domain_name).snapshot
    results = []
    for task in sorted((args.run / "tasks").iterdir(), key=lambda p: int(p.name)):
        if (task / "result.json").is_file():
            results.append(
                inspect_task(task, certs[task.resolve().parents[1].name], snapshot, spec)
            )
    output = dict(
        summary=summarize(results),
        workers={
            w.name: read(w / "preparation.json")
            for w in workers
            if (w / "preparation.json").exists()
        },
        tasks=results,
    )
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        len(results),
        "tasks;",
        sum(len(r["capture_errors"]) for r in results),
        "capture discrepancies",
    )


if __name__ == "__main__":
    main()
