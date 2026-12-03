"""Audit Anchor's saved successful-call projections without executing tools.

Unlike the native journal audit, these traces contain no execution tickets or
complete failed-call history. Results apply to the saved observations, not to a
complete environment execution or natural-language policy compliance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from decimal import InvalidOperation
from pathlib import Path

from soteria import CheckPhase
from soteria.language.values import freeze
from soteria.runtime.checks import (
    PolicyChecker,
    check_outcome,
    check_policies,
    check_precondition,
)
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome

from .bridge import make_engine
from .catalog import TOOLS
from .normalization import arguments, result
from .policies import POLICIES, TASK

SCOPE = f"{len(POLICIES)} formal airline specifications and tool contracts on saved successful-call projections"
LIMITATIONS = [
    "The producers omit errored calls; omitted writes may have partial effects. "
    "Passing saved-trace checks cannot establish full-execution conformance.",
    "Host authorizations, wire replies, complete failed-call history, and final databases "
    "are unavailable; no host evidence agreement or utility is recomputed.",
    "Recorded helper results are evidence claims. Legacy check_no_flown rejects departed "
    "and landed statuses but does not reject every flying/unknown status as the current "
    "helper does; helper implementation equivalence is not verified.",
    "The current route rules require a complete observed leg; independently searched direct "
    "segments do not constitute one connecting-itinerary witness, even if their physical "
    "route is continuous.",
    "Natural-language confirmation, intent, and insurance reasons are outside the formal rules.",
]
COMPATIBILITY = [
    "Remove recursive __type__ serialization tags without importing archived classes.",
    "Project legacy check_no_flown/check_no_cancelled ReservationFlight arguments to "
    "ordered flight_number/date pairs.",
    "Render finite legacy calculate numbers as numeric strings; exact lexical formatting "
    "was not preserved and is irrelevant to its nonempty-result contract.",
]


def _without_tags(value):
    if isinstance(value, dict):
        return {key: _without_tags(item) for key, item in value.items() if key != "__type__"}
    if isinstance(value, list):
        return [_without_tags(item) for item in value]
    return value


def _arguments(row):
    pairs = row["inputs"]
    if not isinstance(pairs, list):
        raise ValueError("Inputs must be a list of named argument pairs")
    args = {}
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2 or type(pair[0]) is not str:
            raise ValueError("Invalid named argument pair")
        key, value = pair
        if key in args:
            raise ValueError(f"Duplicate argument: {key}")
        args[key] = _without_tags(value)
    name = row["action"]
    if name in ("check_no_flown", "check_no_cancelled") and "flights" in args:
        if not isinstance(args["flights"], list):
            raise ValueError("Helper flights must be a list")
        args["flights"] = [
            {key: segment[key] for key in ("flight_number", "date")} for segment in args["flights"]
        ]
    return arguments(name, args)


def _output(name, args, value):
    value = _without_tags(value)
    if name == "calculate" and type(value) in (int, float):
        if not math.isfinite(value):
            raise ValueError("Legacy calculate output must be finite")
        value = str(value)
    return result(name, args, value)


def audit_trace(trace, snapshot=None, *, differential=False):
    """Check every representable boundary and preserve the first failed check.

    Invalid results remain INVALID events and poison later policy evidence. They
    are never silently dropped or recast as unsuccessful native executions.
    Preconditions are checked before output normalization, so a corrupt result
    cannot hide a definite violation already visible at the call boundary.

    ``differential=True`` compares all boundaries with the stateless checker;
    ``differential="finish"`` compares only the final boundary. Both modes run
    the incremental validator at every before/after boundary.
    """
    if differential not in (False, True, "finish"):
        raise ValueError("Differential mode must be False, True, or 'finish'")
    snapshot = snapshot or make_engine().snapshot
    context = freeze({})
    checker = PolicyChecker(snapshot, TASK.id, context)
    history = []
    problems = {}
    specifications = set()
    actions = Counter()
    boundaries = 0
    comparisons = 0
    normalized = 0
    complete_prefix = True

    def problem(identifier, status, message, index, phase, action):
        key = identifier, status
        if key not in problems:
            problems[key] = dict(
                id=identifier,
                status=status,
                message=message,
                first_index=index,
                first_phase=phase,
                first_action=action,
                occurrences=0,
            )
        problems[key]["occurrences"] += 1

    def collect(checks, index, phase, action):
        for check in checks:
            if check.id.startswith("tau2."):
                specifications.add(check.id)
            if check.blocks:
                problem(check.id, check.status.value, check.message, index, phase, action)

    def policy(phase, index, action=None, pending=None):
        nonlocal boundaries, comparisons
        checks = checker.check_current(phase, pending=pending)
        boundaries += 1
        if differential is True or (differential == "finish" and phase == CheckPhase.FINISH):
            reference = check_policies(
                snapshot, TASK.id, context, tuple(history), phase, pending=pending
            )
            comparisons += 1
            if checks != reference:
                problem(
                    "validator.differential",
                    "error",
                    "Incremental and stateless checks disagree",
                    index,
                    phase.value,
                    action,
                )
        collect(checks, index, phase.value, action)

    if not isinstance(trace, list):
        problem("trace.format", "uncheckable", "Missing or invalid trace list", 0, "input", None)
        trace = []
        complete_prefix = False
    for index, row in enumerate(trace, 1):
        name = row.get("action") if isinstance(row, dict) else None
        try:
            if not isinstance(row, dict) or type(name) is not str or name not in TOOLS:
                raise ValueError(f"Unrecognized trace action: {name!r}")
            if row.get("error"):
                raise ValueError("An explicit error row is outside the successful-call format")
            actions[name] += 1
            args = _arguments(row)
            request = CallRequest(f"saved{index}", "airline." + name, args)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            problem("trace.arguments", "uncheckable", str(exc), index, "input", name)
            # Dropping an attempt would corrupt order and freshness. Later
            # independent contracts can still be checked, but policy prefixes
            # no longer represent the input trace.
            complete_prefix = False
            continue
        collect((check_precondition(TOOLS[name], args),), index, "before_call", name)
        if complete_prefix:
            policy(CheckPhase.BEFORE_CALL, index, name, request)
        try:
            outcome = ToolOutcome(OutcomeStatus.SUCCESS, _output(name, args, row["output"]))
            normalized += 1
        except (
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            InvalidOperation,
            AttributeError,
        ) as exc:
            problem("trace.result", "uncheckable", str(exc), index, "after_call", name)
            outcome = ToolOutcome(OutcomeStatus.INVALID, message=str(exc))
        collect(check_outcome(TOOLS[name], args, outcome), index, "after_call", name)
        if complete_prefix:
            event = CallEvent(index, request, outcome)
            history.append(event)
            checker.append(event)
            policy(CheckPhase.AFTER_CALL, index, name)
    if complete_prefix:
        policy(CheckPhase.FINISH, len(trace) + 1)
    issues = [item for item in problems.values() if item["status"] == "violated"]
    unknown = [item for item in problems.values() if item["status"] != "violated"]
    conformance = False if issues else (None if unknown else True)
    return dict(
        conformance=conformance,
        saved_trace_conformance=conformance,
        full_execution_conformance=False if issues else None,
        scope=SCOPE,
        source_steps=len(trace),
        normalized_results=normalized,
        policy_events=len(history),
        checked_boundaries=boundaries,
        differential_scope="all" if differential is True else "finish" if differential else "none",
        differential_comparisons=comparisons,
        differential_mismatches=sum(
            item["occurrences"] for item in unknown if item["id"] == "validator.differential"
        ),
        action_counts=dict(sorted(actions.items())),
        checked_specifications=sorted(specifications),
        issues=issues,
        unknown=unknown,
    )


def _runs(document):
    tasks = document["task_results"]
    if isinstance(tasks, dict):
        entries = tasks.items()
    elif isinstance(tasks, list):
        entries = ((item.get("task_id", index), item) for index, item in enumerate(tasks))
    else:
        raise ValueError("task_results must be an object or a list")
    for task_id, task in entries:
        runs = task.get("runs", [task])
        if not isinstance(runs, list):
            raise ValueError("Task runs must be a list")
        for run_ordinal, run in enumerate(runs):
            yield str(task_id), run_ordinal, run


def _summary(runs):
    counts = Counter(
        "conformant"
        if row["conformance"] is True
        else "violated"
        if row["conformance"] is False
        else "unknown"
        for row in runs
    )
    return dict(
        runs=len(runs),
        conformant=counts["conformant"],
        violated=counts["violated"],
        unknown=counts["unknown"],
        source_steps=sum(row["source_steps"] for row in runs),
        differential_comparisons=sum(row["differential_comparisons"] for row in runs),
        differential_mismatches=sum(row["differential_mismatches"] for row in runs),
        changed_from_recorded=sum(
            row["conformance"] is not row["recorded"].get("conformance") for row in runs
        ),
        recorded_true_now_false=sum(
            row["recorded"].get("conformance") is True and row["conformance"] is False
            for row in runs
        ),
        recorded_false_now_true=sum(
            row["recorded"].get("conformance") is False and row["conformance"] is True
            for row in runs
        ),
    )


def evaluate_file(path, snapshot=None, *, differential=False):
    path = Path(path)
    snapshot = snapshot or make_engine().snapshot
    payload = path.read_bytes()
    document = json.loads(payload)
    runs = []
    for task_id, run_ordinal, run in _runs(document):
        score = audit_trace(run.get("trace"), snapshot, differential=differential)
        score.update(
            task_id=task_id,
            run_ordinal=run_ordinal,
            recorded_run_index=run.get("run_index"),
            recorded={
                key: value
                for key, value in run.items()
                if key not in ("trace", "telemetry", "subgoal_snapshots")
            },
        )
        for count_key in ("tool_calls", "num_trace_steps", "num_trace_events"):
            if count_key in run and run[count_key] != score["source_steps"]:
                score["unknown"].append(
                    dict(
                        id="trace.count",
                        status="uncheckable",
                        message=f"{count_key} differs from the number of saved trace rows",
                        first_index=0,
                        first_phase="input",
                        first_action=None,
                        occurrences=1,
                    )
                )
                if score["conformance"] is True:
                    score["conformance"] = score["saved_trace_conformance"] = None
        runs.append(score)
    return dict(
        source=str(path.resolve()),
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
        recorded_config=document.get("config"),
        recorded_summary=document.get("summary"),
        recorded_command=document.get("command"),
        summary=_summary(runs),
        runs=runs,
    )


def evaluate_corpus(directory, output, *, differential=False, backups=(), progress=False):
    """Read primary JSON reports and separately report explicitly named backups."""
    directory, output = Path(directory), Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if directory.is_dir() and output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Write the audit outside the source corpus directory")
    paths = sorted(directory.rglob("*.json")) if directory.is_dir() else [directory]
    if not paths:
        raise ValueError("No JSON trace reports found")
    if output.resolve() in {path.resolve() for path in (*paths, *map(Path, backups))}:
        raise ValueError("Output must differ from every source")
    root = Path(__file__).resolve().parents[2]

    def evaluator_hashes():
        source_paths = sorted(
            [
                *(root / "src" / "soteria").rglob("*.py"),
                *(root / "benchmarks" / "tau2_airline").glob("*.py"),
            ]
        )
        return {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        }

    source_hashes = evaluator_hashes()
    snapshot = make_engine().snapshot

    def evaluate_paths(items, group):
        checked = []
        for path in items:
            score = evaluate_file(path, snapshot, differential=differential)
            checked.append(score)
            if progress:
                print(
                    f"{group} {path}: {json.dumps(score['summary'])}", file=sys.stderr, flush=True
                )
        return checked

    files = evaluate_paths(paths, "primary")
    supplemental = evaluate_paths(map(Path, backups), "backup")
    for file in (*files, *supplemental):
        if hashlib.sha256(Path(file["source"]).read_bytes()).hexdigest() != file["sha256"]:
            raise ValueError(f"Source changed during audit: {file['source']}")
    if evaluator_hashes() != source_hashes:
        raise ValueError("Evaluator source changed during audit; rerun with a stable checkout")
    report = dict(
        format="soteria.conversational-trace-audit.v1",
        source_root=str(directory.resolve()),
        python_version=sys.version,
        evaluator_source_sha256=source_hashes,
        configuration_fingerprint=snapshot.fingerprint,
        checked_policy_version=2,
        checked_projection_version=2,
        differential_scope="all" if differential is True else "finish" if differential else "none",
        scope=SCOPE,
        execution_completeness="unavailable",
        natural_language_policy_coverage=False,
        limitations=LIMITATIONS,
        compatibility=COMPATIBILITY,
        summary=_summary([run for file in files for run in file["runs"]]),
        files=files,
        supplemental_backups=supplemental,
    )
    # Exclusive creation also protects against a destination created while the
    # read-only audit was running. Never place artifacts in source directories.
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--differential",
        nargs="?",
        const="all",
        choices=("all", "finish"),
        help="Compare with the stateless checker at all boundaries or only trace end",
    )
    parser.add_argument("--backup", type=Path, action="append", default=[])
    parser.add_argument(
        "--progress", action="store_true", help="Print each file's summary to stderr"
    )
    args = parser.parse_args()
    report = evaluate_corpus(
        args.source,
        args.output,
        differential=True if args.differential == "all" else args.differential or False,
        backups=args.backup,
        progress=args.progress,
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
