"""Proof cost of airline segments as the recorded session history grows.

Run: python -m benchmarks.proof_latency --output benchmarks/results/proof-latency.json

Each case records ``k`` completed cancellations (lookup, flown check, cancel)
through the public session hooks with fabricated tool results, then verifies each
segment below against that history. The airline policies and tool contracts
apply throughout.

Segments:

- ``cancel``: a three-call cancellation that should prove;
- ``cancel_unchecked``: the same cancellation without the flown check, which must
  be rejected (paper Figure 7);
- ``branching``: lookup, flown check, then either a cancellation or a passenger
  update, with two halting paths. (Until 2026-11-18 the second write added a bag;
  the baggage-allowance rule now asks that for a profile lookup.)
- ``joins``: a cancellation after ten optional user lookups, so 1,024 paths
  join before the flown check with different call counts.

Segments that invoke the library's certified ``airline.cancel`` procedure are
measured in three encodings (design D20):

- ``invoke``: only the invocation;
- ``invoke_then_cancel``: the invocation, then the plan's own lookup, flown check
  and cancellation of another reservation, which read the logs the procedure
  appended to.

``trace_contracts`` appends the procedure's calls to the plan's trace through its
certificate. ``hidden_calls`` is the earlier compositional encoding, where the
plan's trace lacks those calls. ``inlined`` verifies the procedure's body in
place. Two costs are paid once per verifier and task and are timed separately:
certifying the procedure, and proving the append lemmas of the policies' named
predicates (``lemma_seconds``, reported where a case first needed them).

Programs use the paper's per-state encoding unless ``--encoding paths`` asks for
the per-path baseline, which duplicates every suffix below a join (``joins`` then
exceeds the generation limit). ``--compare-unfolded`` also generates each case
without history folding; both encodings must then reach the same verdict. That
comparison can take minutes.

No model or airline tool is called. Dafny timings are local observations of one
machine, not thresholds; a timeout is reported as unproved, never as a result.
"""

import argparse
import json
import platform
import re
from pathlib import Path
from time import perf_counter

from benchmarks.tau2_airline.bridge import make_engine
from benchmarks.tau2_airline.catalog import TOOL_MAP
from benchmarks.tau2_airline.plans import AirlinePlans
from benchmarks.tau2_airline.policies import TASK
from soteria import CallRequest, OutcomeStatus, ToolOutcome
from soteria.authoring import parse_plan
from soteria.runtime.events import Alignment
from soteria.verification.dafny import plans as dafny_plans
from soteria.verification.dafny.expressions import TranslationError
from soteria.verification.dafny.plans import BACKEND_VERSION, ENCODINGS, generate_plan
from soteria.verification.summaries import SUMMARY_VERSION, SummaryCache, generate_with_summaries

SEGMENT = """def run() -> bool:
    r = tool("airline.get_reservation_details", reservation_id="NEXT")
    if len(r.flights) > 0 and r.status == "" and r.cabin == "business":
        unflown = tool("airline.check_no_flown", flights=r.flights)
        if unflown:
            c = tool("airline.cancel_reservation", reservation_id="NEXT")
            return True
    halt()
"""
UNCHECKED = """def run() -> bool:
    r = tool("airline.get_reservation_details", reservation_id="NEXT")
    if len(r.flights) > 0 and r.status == "" and r.cabin == "business":
        c = tool("airline.cancel_reservation", reservation_id="NEXT")
        return True
    halt()
"""
BRANCHING = """def run() -> bool:
    r = tool("airline.get_reservation_details", reservation_id="NEXT")
    if r.status != "" or len(r.flights) == 0 or len(r.passengers) == 0:
        halt()
    unflown = tool("airline.check_no_flown", flights=r.flights)
    if not unflown:
        halt()
    if r.cabin == "business":
        c = tool("airline.cancel_reservation", reservation_id="NEXT")
        return True
    b = tool("airline.update_reservation_passengers", reservation_id="NEXT", passengers=r.passengers)
    return True
"""
JOINS = (
    "def run() -> bool:\n"
    '    r = tool("airline.get_reservation_details", reservation_id="NEXT")\n'
    '    if r.status != "" or len(r.flights) == 0 or r.cabin != "business":\n'
    "        halt()\n"
    + "".join(
        f"    if r.total_baggages > {i}:\n"
        f'        u{i} = tool("airline.get_user_details", user_id=r.user_id)\n'
        for i in range(10)
    )
    + '    unflown = tool("airline.check_no_flown", flights=r.flights)\n'
    "    if not unflown:\n"
    "        halt()\n"
    '    c = tool("airline.cancel_reservation", reservation_id="NEXT")\n'
    "    return True\n"
)
SEGMENTS = {
    "cancel": (SEGMENT, True),
    "cancel_unchecked": (UNCHECKED, False),
    "branching": (BRANCHING, True),
    "joins": (JOINS, True),
}
INVOKE = (
    "def run() -> bool:\n"
    '    done = invoke("airline.cancel", reservation_id="NEXT", covered_reason=False)\n'
)
INVOKE_SEGMENTS = {
    "invoke": (INVOKE + "    return True\n", True),
    "invoke_then_cancel": (
        INVOKE
        + '    r = tool("airline.get_reservation_details", reservation_id="OTHER")\n'
        '    if len(r.flights) > 0 and r.status == "" and r.cabin == "business":\n'
        '        unflown = tool("airline.check_no_flown", flights=r.flights)\n'
        "        if unflown:\n"
        '            c = tool("airline.cancel_reservation", reservation_id="OTHER")\n'
        "            return True\n"
        "    halt()\n",
        True,
    ),
}
INVOKE_ENCODINGS = ("trace_contracts", "hidden_calls", "inlined")
IDLE = 'def run() -> bool:\n    x = tool("airline.calculate", expression="0")\n    return True\n'


def reservation(identifier, status=""):
    return {
        "reservation_id": identifier,
        "user_id": "user",
        "origin": "SFO",
        "destination": "JFK",
        "flight_type": "one_way",
        "cabin": "business",
        "flights": [{"flight_number": "HAT" + identifier, "date": "2024-05-20"}],
        "itineraries": [],
        "passengers": [{"first_name": "A", "last_name": "B", "dob": "1990-01-01"}],
        "created_at": "2024-05-01T10:00:00",
        "total_baggages": 0,
        "nonfree_baggages": 0,
        "insurance": "no",
        "status": status,
    }


def history(engine, cancellations):
    """Record conformant cancellations as off-plan calls; the monitor checks each."""
    session = engine.start_session(TASK.id, {})
    session.install_unverified_plan(
        parse_plan(IDLE, plan_id="airline.idle", tools=TOOL_MAP).plan, {}
    )
    count = 0

    def call(tool, arguments, result):
        nonlocal count
        count += 1
        request = CallRequest(f"call{count}", "airline." + tool, arguments, Alignment.OFF_PLAN)
        authorization = session.before_call(request)
        if not authorization.allowed:
            raise RuntimeError([c.id for c in authorization.checks if c.blocks])
        feedback = session.after_call(
            authorization.ticket, ToolOutcome(OutcomeStatus.SUCCESS, result)
        )
        if any(check.blocks for check in feedback.checks):
            raise RuntimeError([c.id for c in feedback.checks if c.blocks])

    for position in range(cancellations):
        identifier = f"R{position}"
        booked = reservation(identifier)
        call("get_reservation_details", {"reservation_id": identifier}, booked)
        call("check_no_flown", {"flights": booked["flights"]}, True)
        call(
            "cancel_reservation",
            {"reservation_id": identifier},
            reservation(identifier, "cancelled"),
        )
    return session.history


def measure(engine, plan, events, fold, runner, encoding="graph"):
    # Cold generation: no history checks cached from an earlier case.
    clear = getattr(dafny_plans, "_HISTORY_CHECKS", None)
    if clear is not None:
        clear.clear()
    started = perf_counter()
    try:
        program = generate_plan(
            engine.snapshot, plan, TASK.id, {}, {}, events, fold_history=fold, encoding=encoding
        )
    except TranslationError as exc:
        # A generation limit rejects the whole unit; nothing was verified.
        return {"fold_history": fold, "generation_error": str(exc), "proved": False}
    generated = perf_counter() - started
    # Warm generation: the same session verifying again, e.g. a repaired plan.
    started = perf_counter()
    generate_plan(
        engine.snapshot, plan, TASK.id, {}, {}, events, fold_history=fold, encoding=encoding
    )
    warm = perf_counter() - started
    report = runner.verify(program)
    source = program.source
    return {
        "fold_history": fold,
        "source_bytes": len(source.encode("utf-8")),
        "longest_line": max(len(line) for line in source.splitlines()),
        "asserts": len(re.findall(r"\bassert\b", source)),
        "datatypes": len(re.findall(r"^datatype ", source, re.MULTILINE)),
        "obligations": len(program.obligations),
        "generation_seconds": round(generated, 3),
        "warm_generation_seconds": round(warm, 3),
        "verification_seconds": round(report.elapsed_seconds, 3),
        "proved": report.proved,
        "failures": len(report.failures),
        "timed_out": "timeout" in report.diagnostics.lower()
        or "timed out" in report.diagnostics.lower(),
    }


def measure_invoke(engine, plan, events, runner, caches, encoding="graph"):
    """One invoking segment in the three encodings; each generation is cold."""
    results = {}
    for name in INVOKE_ENCODINGS:
        dafny_plans._HISTORY_CHECKS.clear()
        cache = caches.get(name)
        # Certificates are cached per task, so they are not part of a proposal's cost.
        selected = None if cache is None else cache.select(plan, TASK.id, {})
        lemmas = 0.0 if cache is None else cache.lemmas.elapsed_seconds
        started = perf_counter()
        if cache is None:
            program = generate_plan(
                engine.snapshot, plan, TASK.id, {}, {}, events, encoding=encoding
            )
        else:
            program = generate_with_summaries(
                cache, plan, TASK.id, {}, {}, events, selected=selected
            )
        generated = perf_counter() - started
        # Lemmas are proved during generation, the first time a program needs them.
        lemmas = 0.0 if cache is None else cache.lemmas.elapsed_seconds - lemmas
        generated -= lemmas
        report = runner.verify(program)
        obligations = {item.id: item for item in program.obligations}
        results[name] = {
            "source_bytes": len(program.source.encode("utf-8")),
            "certified_subplans": len(selected or ()),
            "generation_seconds": round(generated, 3),
            "lemma_seconds": round(lemmas, 3),
            "verification_seconds": round(report.elapsed_seconds, 3),
            "proved": report.proved,
            "not_proved": sorted(
                {
                    obligations[identifier].subject
                    for failure in report.failures
                    for identifier in failure.obligations
                }
            ),
            "timed_out": "timeout" in report.diagnostics.lower()
            or "timed out" in report.diagnostics.lower(),
        }
    return results


def run(cancellations, timeout, compare_unfolded, encoding="graph"):
    engine = make_engine(timeout=timeout)
    runner = engine._verification.runner
    plans = {
        name: (parse_plan(source, plan_id=f"airline.{name}", tools=TOOL_MAP).plan, expected)
        for name, (source, expected) in SEGMENTS.items()
    }
    library = {plan.id: plan for plan in AirlinePlans.plans}
    invoking = {
        name: (
            parse_plan(source, plan_id=f"airline.{name}", tools=TOOL_MAP, plans=library).plan,
            expected,
        )
        for name, (source, expected) in INVOKE_SEGMENTS.items()
    }
    caches = {
        "trace_contracts": SummaryCache(engine.snapshot, runner),
        "hidden_calls": SummaryCache(engine.snapshot, runner, trace_contracts=False),
    }
    certification = {}
    for name, cache in caches.items():
        started = perf_counter()
        certified = cache.certify(library["airline.cancel"], TASK.id, {})
        certification[name] = {
            "seconds": round(perf_counter() - started, 3),
            "certified": certified is not None,
        }
    cases = []
    for count in cancellations:
        events = history(engine, count)
        case = {"history_events": len(events), "segments": {}, "invoke_segments": {}}
        for name, (plan, expected) in invoking.items():
            measured = measure_invoke(engine, plan, events, runner, caches, encoding)
            # The plan's trace must contain the procedure's calls for a sound verdict.
            if not measured["trace_contracts"]["timed_out"]:
                assert measured["trace_contracts"]["proved"] == expected, (name, count, measured)
            case["invoke_segments"][name] = {"expected": expected, **measured}
        for name, (plan, expected) in plans.items():
            folded = measure(engine, plan, events, True, runner, encoding)
            entry = {"expected": expected, "folded": folded}
            if not folded.get("timed_out") and "generation_error" not in folded:
                assert folded["proved"] == expected, (name, count, folded)
            if compare_unfolded:
                plain = measure(engine, plan, events, False, runner, encoding)
                # A timeout or generation limit is not a verdict; otherwise they agree.
                if not any(
                    item.get("timed_out") or "generation_error" in item for item in (folded, plain)
                ):
                    assert folded["proved"] == plain["proved"], (name, count, folded, plain)
                entry["unfolded"] = plain
            case["segments"][name] = entry
        cases.append(case)
    return {
        "format": 4,
        "dafny_backend": BACKEND_VERSION,
        "summary_version": SUMMARY_VERSION,
        "certification": certification,
        "invoke_segments": {name: source for name, (source, _) in INVOKE_SEGMENTS.items()},
        "encoding": encoding,
        "dafny": getattr(runner, "executable", None) and Path(runner.executable).name,
        "python": platform.python_version(),
        "timeout_seconds": timeout,
        "segments": {name: source for name, (source, _) in SEGMENTS.items()},
        "cases": cases,
    }


def describe(item):
    if "generation_error" in item:
        return "generation limit"
    verdict = "proved" if item["proved"] else "TIMEOUT" if item["timed_out"] else "rejected"
    return (
        f"gen {item['generation_seconds']:5.2f}s warm {item.get('warm_generation_seconds', 0):5.2f}s"
        f" verify {item['verification_seconds']:5.2f}s "
        f"{item['source_bytes']:6d}B {item['asserts']:4d}a {item['datatypes']:3d}dt {verdict}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cancellations", type=int, nargs="+", default=[0, 2, 4, 8])
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--compare-unfolded", action="store_true")
    parser.add_argument("--encoding", choices=ENCODINGS, default="graph")
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error("Refusing to overwrite an existing report")
    report = run(
        arguments.cancellations, arguments.timeout, arguments.compare_unfolded, arguments.encoding
    )
    arguments.output.write_text(json.dumps(report, indent=2) + "\n")
    for case in report["cases"]:
        for name, entry in case["segments"].items():
            print(f"{case['history_events']:3d} events {name:17s} {describe(entry['folded'])}")
        for name, entry in case["invoke_segments"].items():
            for encoding in INVOKE_ENCODINGS:
                item = entry[encoding]
                verdict = (
                    "proved" if item["proved"] else "TIMEOUT" if item["timed_out"] else "rejected"
                )
                once = item["lemma_seconds"]
                print(
                    f"{case['history_events']:3d} events {name:18s} {encoding:15s} "
                    f"gen {item['generation_seconds']:5.2f}s "
                    f"verify {item['verification_seconds']:5.2f}s "
                    f"{item['source_bytes']:6d}B {verdict}"
                    + (f" (+{once:.2f}s lemmas, once)" if once else "")
                )
    for name, item in report["certification"].items():
        print(
            f"certify airline.cancel, {name}: {item['seconds']:.2f}s "
            f"certified={item['certified']}"
        )


if __name__ == "__main__":
    main()
