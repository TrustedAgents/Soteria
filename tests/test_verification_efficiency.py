"""Encoding, caching, and compositional changes that make verification cheaper.

Each test pins a semantic property the optimization must keep, not a timing.
"""

import sys
from types import SimpleNamespace

import pytest
from test_dafny_plans import runner as base_runner
from test_dafny_reports import program
from test_modular_summaries import TASK, configuration, echo_child
from test_verified_admission import StubRunner

from benchmarks.tau2_airline.catalog import TOOL_MAP
from benchmarks.tau2_airline.policies import POLICIES, SCHEMA
from examples.airline.application import make_engine as airline_example
from examples.airline.task import CANCEL as CANCEL_TASK
from examples.airline.tools import CANCEL, LOOKUP
from soteria import CheckPhase, Specification
from soteria.authoring import parse_expression, parse_plan
from soteria.language.closure import prefix_closed
from soteria.verification.dafny import plans as dafny_plans
from soteria.verification.dafny.plans import generate_plan, history_checks, policy_placements
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import (
    Failure,
    ObligationResult,
    ProofStatus,
    VerificationReport,
)
from soteria.verification.service import VerificationService, deterministic_rejection
from soteria.verification.summaries import CERTIFICATION_SECONDS

RESULTS = 'results["airline.get_reservation_details"]'
ATTEMPTS = 'attempts["airline.cancel_reservation"]'


@pytest.mark.parametrize(
    "text, closed",
    [
        (f"all(any(r.index < c.index for r in {RESULTS}) for c in {ATTEMPTS})", True),
        (f"all(c.index > 0 for c in {ATTEMPTS})", True),
        ("True", True),
        # A later witness: a readback obligation is not prefix-closed.
        (f"all(any(r.index > c.index for r in {RESULTS}) for c in {ATTEMPTS})", False),
        # A witness that is not ordered before the trigger may come later.
        (
            f"all(any(r.args.reservation_id == c.args.reservation_id for r in {RESULTS})"
            f" for c in {ATTEMPTS})",
            False,
        ),
        # A result row at the trigger's index is absent before the call returns.
        (f"all(any(r.index <= c.index for r in {RESULTS}) for c in {ATTEMPTS})", False),
        (f"not all(c.index > 3 for c in {ATTEMPTS})", False),
        (f"count(c.index > 0 for c in {ATTEMPTS}) <= 1", False),
        (f"len({ATTEMPTS}) <= 1", False),
    ],
)
def test_prefix_closure_is_conservative(text, closed):
    assert prefix_closed(parse_expression(text, SCHEMA)) is closed


def test_every_airline_rule_is_checked_once_at_terminal_states():
    for policy in POLICIES:
        for spec in policy.specifications:
            assert policy_placements(spec) == ("terminal",), spec.id


def test_other_rules_keep_their_call_boundary_checks():
    readback = parse_expression(
        f"all(any(r.index > c.index for r in {RESULTS}) for c in {ATTEMPTS})", SCHEMA
    )
    assert policy_placements(Specification("app.readback", readback)) == (
        "terminal",
        "after_call",
        "before_call",
    )
    boundary = Specification("app.boundary", readback, (CheckPhase.BEFORE_CALL,))
    assert policy_placements(boundary) == ("before_call",)


@pytest.fixture
def runner():
    return base_runner.__wrapped__()


def example_plan(source):
    return parse_plan(
        source, plan_id="airline.probe", tools={t.id: t for t in (LOOKUP, CANCEL)}
    ).plan


def test_a_call_on_a_halting_path_is_still_checked(runner):
    engine, _ = airline_example(dafny=runner)
    # Cancels without the required inspection, then refuses to finish.
    plan = example_plan(
        "def probe(reservation: str) -> bool:\n"
        '    done = tool("airline.cancel", reservation=reservation)\n'
        "    halt()\n"
    )
    session = engine.start_session(CANCEL_TASK.id, {"reservation": "R1"})
    report = session.verify(plan, {"reservation": "R1"}).report
    assert not report.proved
    failed = {item.obligation.subject for item in report.results if item.obligation.lines}
    assert "airline.eligibility.spec" in failed


def test_a_halt_need_not_meet_completion_rules(runner):
    engine, _ = airline_example(dafny=runner)
    # The finish rule requires a cancellation; a refusal never completes the task.
    plan = example_plan(
        "def probe(reservation: str) -> bool:\n"
        '    record = tool("airline.lookup", reservation=reservation)\n'
        "    halt()\n"
    )
    session = engine.start_session(CANCEL_TASK.id, {"reservation": "R1"})
    report = session.verify(plan, {"reservation": "R1"}).report
    assert report.proved, report.diagnostics


def test_unused_results_do_not_assume_their_postconditions():
    from benchmarks.tau2_airline.bridge import make_engine
    from benchmarks.tau2_airline.policies import TASK as AIRLINE

    engine = make_engine()
    unused = parse_plan(
        "def run() -> bool:\n"
        '    found = tool("airline.search_direct_flight", origin="SFO", destination="JFK",'
        ' date="2024-05-20")\n'
        "    return True\n",
        plan_id="airline.unused",
        tools=TOOL_MAP,
    ).plan
    used = parse_plan(
        "def run() -> bool:\n"
        '    r = tool("airline.get_reservation_details", reservation_id="R")\n'
        "    if len(r.flights) > 0:\n"
        "        return True\n"
        "    halt()\n",
        plan_id="airline.used",
        tools=TOOL_MAP,
    ).plan
    unused_source = generate_plan(engine.snapshot, unused, AIRLINE.id, {}).source
    used_source = generate_plan(engine.snapshot, used, AIRLINE.id, {}).source
    assert "assume" not in unused_source
    assert "postcondition not needed" in unused_source
    assert "assume {:axiom}" in used_source


def test_library_plans_are_admitted_from_one_certificate():
    runner = StubRunner()
    verifier = VerificationService(configuration(child=echo_child()), runner)
    first = verifier.verify(echo_child(), TASK.id, {"x": 3}, {})
    assert first.report.proved and runner.calls == 1
    second = verifier.verify(echo_child(), TASK.id, {"x": 5}, {})
    assert second.report.proved and runner.calls == 1  # No further verifier run.
    verifier.validate(second, TASK.id, {"x": 5}, {})
    assert second.report.program.source_map["admission"]["kind"] == "certified_library_plan"
    refused = verifier.verify(echo_child(), TASK.id, {"x": -1}, {})
    assert not refused.report.proved and runner.calls == 1
    (admission,) = [r for r in refused.report.results if r.obligation.id == "admission"]
    assert admission.status == ProofStatus.DISPROVED


def test_a_failed_certificate_is_not_retried_on_every_use():
    runner = StubRunner(ProofStatus.UNKNOWN)
    verifier = VerificationService(configuration(child=echo_child()), runner)
    child = echo_child()
    verifier.verify(child, TASK.id, {"x": 3}, {})
    calls = runner.calls
    verifier.verify(child, TASK.id, {"x": 4}, {})
    # Only the ordinary proof of the new bindings ran, not the certificate again.
    assert runner.calls == calls + 1


def report_with(failures, diagnostics=""):
    source = program()
    return VerificationReport(
        source,
        "4.10.0",
        tuple(ObligationResult(item, ProofStatus.UNKNOWN) for item in source.obligations),
        1.0,
        diagnostics,
        failures,
    )


def test_only_reproducible_rejections_are_cached():
    obligation = program().obligations[0].id
    attributed = (Failure(1, "assertion might not hold", (obligation,)),)
    assert deterministic_rejection(report_with(attributed))
    assert not deterministic_rejection(report_with(()))
    assert not deterministic_rejection(report_with((Failure(1, "timed out", ()),)))
    assert not deterministic_rejection(
        report_with(attributed, "Verification of 'VerifyPlan' timed out after 60 seconds")
    )


def test_the_version_check_runs_once_per_executable(tmp_path):
    executable, count = tmp_path / "fake_dafny", tmp_path / "versions"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "if sys.argv[1] == '--version':\n"
        f"    path = pathlib.Path({str(count)!r})\n"
        "    path.write_text(path.read_text() + 'x' if path.exists() else 'x')\n"
        "    print('4.10.0')\n"
        "else:\n"
        "    sys.exit(4)\n"
    )
    executable.chmod(0o700)
    backend = DafnyRunner(str(executable), timeout_seconds=5)
    for _ in range(3):
        assert backend.verify(program()).backend_version == "4.10.0"
    assert count.read_text() == "x"


def test_history_checks_extend_a_cached_prefix_exactly():
    from benchmarks.proof_latency import history
    from benchmarks.tau2_airline.bridge import make_engine
    from benchmarks.tau2_airline.policies import TASK as AIRLINE

    engine = make_engine()
    events = history(engine, 2)
    dafny_plans._HISTORY_CHECKS.clear()
    incremental = (
        history_checks(engine.snapshot, AIRLINE.id, {}, events[:2]),
        history_checks(engine.snapshot, AIRLINE.id, {}, events),
        history_checks(engine.snapshot, AIRLINE.id, {}, events[:4]),
    )
    dafny_plans._HISTORY_CHECKS.clear()
    fresh = history_checks(engine.snapshot, AIRLINE.id, {}, events)
    assert incremental[1] == fresh
    assert incremental[0] == fresh[:2] and incremental[2] == fresh[:4]
    # A different history is never served from the cached one.
    changed = events[:1] + events[2:]
    assert history_checks(engine.snapshot, AIRLINE.id, {}, changed) != fresh


def test_compositional_verification_is_the_default():
    assert VerificationService(configuration(), StubRunner()).modular


def airline_plan(source, name):
    return parse_plan(source, plan_id=f"airline.{name}", tools=TOOL_MAP).plan


def test_a_tree_shaped_plan_has_one_copy_of_each_state_without_dispatch():
    from benchmarks.proof_latency import BRANCHING
    from benchmarks.tau2_airline.bridge import make_engine
    from benchmarks.tau2_airline.policies import TASK as AIRLINE

    engine = make_engine()
    plan = airline_plan(BRANCHING, "branching")
    shared = generate_plan(engine.snapshot, plan, AIRLINE.id, {})
    paths = generate_plan(engine.snapshot, plan, AIRLINE.id, {}, encoding="paths")
    assert shared.source == paths.source
    assert "control" not in shared.source


def test_joined_paths_share_one_block_and_stay_linear(runner):
    from benchmarks.proof_latency import JOINS
    from benchmarks.tau2_airline.bridge import make_engine
    from benchmarks.tau2_airline.policies import TASK as AIRLINE

    engine = make_engine()
    plan = airline_plan(JOINS, "joins")  # 1,024 paths
    program = generate_plan(engine.snapshot, plan, AIRLINE.id, {})
    assert "Shared graph" in program.source
    assert len(program.source) < 40000
    report = runner.verify(program)
    assert report.proved, report.diagnostics
    # Without the flown check the cancellation must still be rejected after the joins.
    unchecked = JOINS.replace(
        '    unflown = tool("airline.check_no_flown", flights=r.flights)\n'
        "    if not unflown:\n"
        "        halt()\n",
        "",
    )
    report = runner.verify(
        generate_plan(engine.snapshot, airline_plan(unchecked, "unchecked"), AIRLINE.id, {})
    )
    assert not report.proved
    assert "tau2.cancel_no_flown_segments.spec" in {
        item.obligation.subject for item in report.results if item.status != ProofStatus.PROVED
    }


def test_a_join_keeps_only_the_facts_every_incoming_edge_agrees_on():
    from benchmarks.tau2_airline.bridge import make_engine
    from benchmarks.tau2_airline.policies import TASK as AIRLINE
    from soteria.language.expressions import Field, Operation, Operator, Variable, literal
    from soteria.language.values import freeze
    from soteria.verification.dafny.expressions import ExpressionEncoder
    from soteria.verification.dafny.traces import TraceEncoder

    snapshot = make_engine().snapshot
    lookup, check = "airline.get_reservation_details", "airline.check_no_flown"
    trace = TraceEncoder(
        ExpressionEncoder(),
        {tool.id: tool for tool in snapshot.tools},
        snapshot.task(AIRLINE.id).context,
        freeze({}),
    )
    start = trace.snapshot()
    trace.attempt(lookup, "args1")
    short = trace.snapshot()
    trace.attempt(check, "args2")
    long = trace.snapshot()
    trace.restore(start)
    trace.join([short, long])
    assert trace.counts["attempts", lookup] == 1
    assert trace.counts["attempts", check] is None
    assert trace.index_value is None
    first = Operation(Operator.AT, (Field(Variable("attempts"), lookup), literal(0)))
    assert trace.constants[Field(first, "index")] == literal(1)
    assert trace.versions["attempts", lookup] == short[3]["attempts", lookup]
    assert trace.versions["attempts", check] not in (
        short[3]["attempts", check],
        long[3]["attempts", check],
    )
    # Every path has the lookup row; only one has the check (design D24).
    assert trace.floors["attempts", lookup] == 1
    assert trace.floors["attempts", check] == 0
    assert trace.sequence_floors == {}
    # A row appended after the join is at an unknown position: no new lower bound.
    trace.restore(start)
    trace.attempt(check, "args0")
    both = trace.snapshot()
    trace.attempt(check, "args3")
    trace.join([both, trace.snapshot()])
    assert trace.counts["attempts", check] is None
    assert trace.sequence_floors == {Field(Variable("attempts"), check): 1}
    trace.attempt(check, "args4")
    assert trace.sequence_floors == {Field(Variable("attempts"), check): 1}


@pytest.mark.parametrize("cancellations", [0, 1, 4])
def test_a_witness_before_a_join_is_found_whatever_the_history(runner, cancellations):
    """The inlined procedure's flown check is in its log on every path into the halt.

    One path into the parent's shared halt makes a second flown check and the
    other does not, so the log's length is unknown there. The procedure's own
    check is the witness for its cancellation, and with recorded events it is
    not the log's first row. It was not found, and this correct plan was
    rejected.
    """
    from benchmarks.proof_latency import INVOKE_SEGMENTS, history
    from benchmarks.tau2_airline.bridge import make_engine
    from benchmarks.tau2_airline.plans import AirlinePlans
    from benchmarks.tau2_airline.policies import TASK as AIRLINE

    engine = make_engine()
    events = history(engine, cancellations)
    library = {plan.id: plan for plan in AirlinePlans.plans}
    source, _ = INVOKE_SEGMENTS["invoke_then_cancel"]

    def verify(text, name):
        plan = parse_plan(text, plan_id=f"airline.{name}", tools=TOOL_MAP, plans=library).plan
        # No certificates are passed, so the procedure's body is inlined.
        return runner.verify(generate_plan(engine.snapshot, plan, AIRLINE.id, {}, {}, events))

    report = verify(source, "invoke_then_cancel")
    assert report.proved, report.diagnostics
    # The parent's own cancellation without its flown check is still rejected.
    guarded = "        if unflown:\n"
    assert guarded in source
    report = verify(source.replace(guarded, "        if True:\n"), "unchecked")
    assert not report.proved
    assert "tau2.cancel_no_flown_segments.spec" in {
        item.obligation.subject for item in report.results if item.status != ProofStatus.PROVED
    }


def test_element_independent_conditions_are_not_quantified():
    from benchmarks.tau2_airline.bridge import make_engine
    from benchmarks.tau2_airline.plans import AirlinePlans
    from benchmarks.tau2_airline.policies import TASK as AIRLINE
    from soteria.verification.summaries import _default

    engine = make_engine()
    book = next(plan for plan in AirlinePlans.plans if plan.id == "airline.book_oneway")
    source = generate_plan(
        engine.snapshot, book, AIRLINE.id, _default(book.parameters), universal_inputs=True
    ).source
    # The payment guard's freshness condition was one 84 KB assertion. The bound
    # leaves room for the baggage-allowance tests and the route searches the
    # procedure has since gained (41 KB, longest line 2.3 KB).
    assert len(source) < 45000
    assert max(len(line) for line in source.splitlines()) < 5000


def test_certification_runs_with_a_short_time_limit():
    limits = []

    class Runner(StubRunner):
        def limited(self, seconds):
            limits.append(seconds)
            return self

    runner = Runner()
    verifier = VerificationService(configuration(child=echo_child()), runner)
    assert verifier.verify(echo_child(), TASK.id, {"x": 3}, {}).report.proved
    assert limits == [CERTIFICATION_SECONDS] and runner.calls == 1
    assert DafnyRunner(timeout_seconds=60).limited(10).timeout_seconds == 10
    short = DafnyRunner(timeout_seconds=5)
    assert short.limited(10) is short


def test_history_instances_are_settled_only_for_rules_checked_after_calls():
    from dataclasses import replace

    from benchmarks.proof_latency import SEGMENT, history
    from benchmarks.tau2_airline.bridge import make_engine
    from benchmarks.tau2_airline.catalog import AirlineCatalog
    from benchmarks.tau2_airline.policies import TASK as AIRLINE
    from soteria import Soteria

    rule = next(p for p in POLICIES if p.id == "tau2.cancel_no_flown_segments")

    def engine(phases):
        spec = replace(rule.specifications[0], phases=phases)
        policies = SimpleNamespace(
            namespace="tau2.airline.policies",
            version="1",
            types=(),
            policies=(replace(rule, specifications=(spec,)),),
        )
        return Soteria(tools=(AirlineCatalog(),), policies=(policies,), task_types=(AIRLINE,))

    events = history(make_engine(), 2)
    plan = airline_plan(SEGMENT, "cancel")
    after = engine((CheckPhase.BEFORE_CALL, CheckPhase.AFTER_CALL))
    before = engine((CheckPhase.BEFORE_CALL,))
    settled = generate_plan(after.snapshot, plan, AIRLINE.id, {}, {}, events).source
    unsettled = generate_plan(before.snapshot, plan, AIRLINE.id, {}, {}, events).source
    # The recorded cancellations are re-derived only for the before-call rule.
    assert len(unsettled) > len(settled)
