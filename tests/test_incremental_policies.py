"""Differential coverage against the independent complete-history checker."""

from dataclasses import replace
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from test_checks import TASK, TOOL, configuration

from soteria import Policy, Specification, load_configuration
from soteria.interfaces.policies import CheckPhase
from soteria.language.expressions import (
    Field,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Variable,
    literal,
)
from soteria.language.values import freeze
from soteria.runtime.checks import CheckStatus, PolicyChecker, check_policies, evaluate
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.trace import TraceIndex, trace_bindings


def setup():
    formula = Quantifier(
        QuantifierKind.ALL,
        "call",
        Field(Variable("results"), TOOL.id),
        Operation(Operator.GE, (Field(Variable("call"), "result"), literal(0))),
    )
    return configuration(
        Policy(
            "sample.positive",
            "Positive results",
            (
                Specification("sample.positive.spec", formula),
                Specification(
                    "sample.finish.spec",
                    Quantifier(
                        QuantifierKind.ANY,
                        "call",
                        Field(Variable("attempts"), TOOL.id),
                        literal(True),
                    ),
                    (CheckPhase.FINISH,),
                ),
            ),
        )
    )


def event(index, result=1, status=OutcomeStatus.SUCCESS):
    return CallEvent(index, CallRequest(f"c{index}", TOOL.id, {}), ToolOutcome(status, result))


def compare(checker, snapshot, events, phase, pending=None):
    assert checker.check(events, phase, pending=pending) == check_policies(
        snapshot, TASK.id, freeze({}), tuple(events), phase, pending=pending
    )


def test_incremental_and_reference_agree_on_all_phases_generated_prefixes_and_pending():
    snapshot = setup()
    checker = PolicyChecker(snapshot, TASK.id, {})
    history = []
    rng = Random(42)
    for index in range(1, 45):
        pending = CallRequest(f"c{index}", TOOL.id, {})
        compare(checker, snapshot, history, CheckPhase.BEFORE_CALL, pending)
        compare(checker, snapshot, history, CheckPhase.FINISH)
        status = rng.choice((OutcomeStatus.SUCCESS, OutcomeStatus.FAILED, OutcomeStatus.UNCERTAIN))
        history.append(event(index, rng.randint(-1, 5), status))
        compare(checker, snapshot, history, CheckPhase.AFTER_CALL)
    # Going backwards or replacing same-length data cannot reuse a different prefix.
    compare(checker, snapshot, history[:5], CheckPhase.FINISH)
    altered = [replace(history[0], outcome=ToolOutcome(OutcomeStatus.SUCCESS, -100))]
    compare(checker, snapshot, altered, CheckPhase.FINISH)


@pytest.mark.parametrize(
    "bad",
    [
        event(2),
        event(1, "wrong type"),
        event(1, status=OutcomeStatus.INVALID),
        replace(event(1), request=CallRequest("c1", "sample.unknown", {})),
    ],
)
def test_malformed_histories_are_not_hidden_by_cached_formulas(bad):
    snapshot = setup()
    checker = PolicyChecker(snapshot, TASK.id, {})
    compare(checker, snapshot, [], CheckPhase.AFTER_CALL)
    compare(checker, snapshot, [bad], CheckPhase.AFTER_CALL)
    compare(checker, snapshot, [bad, event(2)], CheckPhase.FINISH)
    compare(checker, snapshot, [event(1)], CheckPhase.FINISH)
    compare(checker, snapshot, [event(1), event(1)], CheckPhase.FINISH)


def test_pending_overlay_never_commits_and_duplicate_pending_is_an_error():
    snapshot = setup()
    checker = PolicyChecker(snapshot, TASK.id, {})
    checker.append(event(1))
    before = checker.index.bindings()
    for name in ("proposal1", "proposal2", "c1"):
        pending = CallRequest(name, TOOL.id, {})
        compare(checker, snapshot, checker.events, CheckPhase.BEFORE_CALL, pending)
        assert checker.index.bindings() is before
        assert len(checker.events) == 1


def test_no_applicable_policy_check_does_not_inspect_history_but_validates_api():
    snapshot = load_configuration(task_types=(TASK,))
    with patch("soteria.runtime.checks.trace_bindings", side_effect=AssertionError("scanned")):
        assert check_policies(snapshot, TASK.id, {}, object(), CheckPhase.FINISH) == ()
        with pytest.raises(TypeError, match="phase"):
            check_policies(snapshot, TASK.id, {}, (), "finish")
        with pytest.raises(ValueError, match="before-call"):
            check_policies(
                snapshot, TASK.id, {}, (), CheckPhase.FINISH, pending=CallRequest("x", TOOL.id, {})
            )
        with pytest.raises(ValueError, match="Unknown task"):
            check_policies(snapshot, "missing.task", {}, (), CheckPhase.FINISH)


def test_unformalized_and_scheduled_policies_are_preserved_without_scanning():
    snapshot = configuration(Policy("sample.unformalized", "Missing rule", ()))
    with patch("soteria.runtime.checks.trace_bindings", side_effect=AssertionError("scanned")):
        assert (
            check_policies(snapshot, TASK.id, {}, (), CheckPhase.FINISH)[0].status
            == CheckStatus.UNCHECKABLE
        )
    snapshot = configuration(
        Policy(
            "sample.later",
            "Later",
            (Specification("sample.later.spec", literal(True), (CheckPhase.FINISH,)),),
        )
    )
    with patch("soteria.runtime.checks.trace_bindings", side_effect=AssertionError("scanned")):
        result = check_policies(snapshot, TASK.id, {}, (), CheckPhase.BEFORE_CALL)[0]
        assert result.status == CheckStatus.PENDING and not result.required_now


def test_unchanged_log_formulas_reuse_results_but_new_indices_in_pending_do_not():
    other = replace(TOOL, id="sample.other")
    first = Quantifier(
        QuantifierKind.ALL,
        "call",
        Field(Variable("attempts"), TOOL.id),
        Operation(Operator.LE, (Field(Variable("call"), "index"), literal(1))),
    )
    # A disjunction is not checked per row, so the whole formula is cached.
    formula = Operation(Operator.OR, (first, literal(False)))
    policy = Policy(
        "sample.first", "Read must be first", (Specification("sample.first.spec", formula),)
    )
    snapshot = load_configuration(
        tools=[
            SimpleNamespace(namespace="sample.tools", version="1", types=(), tools=(TOOL, other))
        ],
        policies=[
            SimpleNamespace(namespace="sample.rules", version="1", types=(), policies=(policy,))
        ],
        task_types=(TASK,),
    )
    checker = PolicyChecker(snapshot, TASK.id, {})
    pending = CallRequest("read", TOOL.id, {})
    with patch("soteria.runtime.checks.evaluate", wraps=evaluate) as compute:
        assert not checker.check_current(CheckPhase.BEFORE_CALL, pending=pending)[0].blocks
        checker.append(
            CallEvent(1, CallRequest("other", other.id, {}), ToolOutcome(OutcomeStatus.SUCCESS, 1))
        )
        assert checker.check_current(CheckPhase.BEFORE_CALL, pending=pending)[0].blocks
        assert compute.call_count == 2  # The pending row's global index changed.
        checker.check_current(CheckPhase.FINISH)
        previous = compute.call_count
        checker.append(
            CallEvent(2, CallRequest("other2", other.id, {}), ToolOutcome(OutcomeStatus.SUCCESS, 2))
        )
        checker.check_current(CheckPhase.FINISH)
        assert compute.call_count == previous


def test_trace_index_preserves_previous_views_and_validates_only_new_events():
    index = TraceIndex({TOOL.id: TOOL}, freeze({}))
    old = index.bindings()
    events = [event(i) for i in range(1, 20)]
    from soteria.runtime.trace import conforms

    with patch("soteria.runtime.trace.conforms", wraps=conforms) as validate:
        for item in events:
            index.append(item)
        assert validate.call_count == 2 * len(events)
        assert index.bindings() == trace_bindings({TOOL.id: TOOL}, freeze({}), events)
    assert old["attempts"][TOOL.id] == ()
    assert index.bindings() is index.bindings()


def test_per_row_rules_evaluate_each_appended_row_once_and_pending_rows_afresh():
    snapshot = setup()
    checker = PolicyChecker(snapshot, TASK.id, {})
    from soteria.runtime import checks

    seen = []

    def counting(quantifier, items, bindings, schema):
        seen.append(len(items))
        return checks_evaluate_rows(quantifier, items, bindings, schema)

    checks_evaluate_rows = checks.evaluate_rows
    with patch("soteria.runtime.checks.evaluate_rows", side_effect=counting):
        for index in range(1, 30):
            checker.check_current(
                CheckPhase.BEFORE_CALL, pending=CallRequest(f"c{index}", TOOL.id, {})
            )
            checker.append(event(index))
            checker.check_current(CheckPhase.AFTER_CALL)
    # One results row per event, evaluated once; the finish-only rule is pending.
    assert sum(seen) <= 2 * 29 + 29


def airline_event(index, tool, arguments, result, status=OutcomeStatus.SUCCESS):
    return CallEvent(
        index,
        CallRequest(f"call{index}", "airline." + tool, arguments),
        ToolOutcome(status, result if status == OutcomeStatus.SUCCESS else None),
    )


def test_per_row_airline_rules_match_the_reference_checker_with_violations():
    from benchmarks.proof_latency import reservation
    from benchmarks.tau2_airline.bridge import make_engine
    from benchmarks.tau2_airline.policies import TASK as AIRLINE

    snapshot = make_engine().snapshot
    rng = Random(7)
    calls = []
    for position in range(14):
        identifier = f"R{rng.randint(0, 3)}"
        booked = reservation(identifier, rng.choice(("", "", "cancelled")))
        choice = rng.random()
        if choice < 0.4:
            calls.append(("get_reservation_details", {"reservation_id": identifier}, booked))
        elif choice < 0.65:
            calls.append(("check_no_flown", {"flights": booked["flights"]}, rng.random() < 0.7))
        else:
            # Cancellations with and without the required evidence.
            calls.append(
                (
                    "cancel_reservation",
                    {"reservation_id": identifier},
                    reservation(identifier, "cancelled"),
                )
            )
    checker = PolicyChecker(snapshot, AIRLINE.id, {})
    history = []
    statuses = (OutcomeStatus.SUCCESS,) * 4 + (OutcomeStatus.FAILED,)
    for index, (tool, arguments, result) in enumerate(calls, 1):
        pending = CallRequest(f"call{index}", "airline." + tool, arguments)
        for phase, extra in ((CheckPhase.BEFORE_CALL, pending), (CheckPhase.FINISH, None)):
            assert checker.check(history, phase, pending=extra) == check_policies(
                snapshot, AIRLINE.id, freeze({}), tuple(history), phase, pending=extra
            )
        history.append(airline_event(index, tool, arguments, result, rng.choice(statuses)))
        assert checker.check(history, CheckPhase.AFTER_CALL) == check_policies(
            snapshot, AIRLINE.id, freeze({}), tuple(history), CheckPhase.AFTER_CALL
        )
    statuses = {
        item.status
        for item in check_policies(
            snapshot, AIRLINE.id, freeze({}), tuple(history), CheckPhase.AFTER_CALL
        )
    }
    assert CheckStatus.VIOLATED in statuses and CheckStatus.SATISFIED in statuses
