from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace

import pytest

from soteria import Effects, Policy, Specification, TaskType, ToolDefinition, load_configuration
from soteria.interfaces.policies import CheckPhase
from soteria.language.expressions import Field, Quantifier, QuantifierKind, Variable, literal
from soteria.language.plans import Call, PlanDefinition, State, Terminal, Transition
from soteria.language.types import Primitive, RecordType
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.session import Session, SessionError

READ = ToolDefinition("sample.read", RecordType(), Primitive.INT, effects=Effects(("data",), ()))
WRITE = ToolDefinition("sample.write", RecordType(), Primitive.UNIT, effects=Effects((), ("data",)))
TASK = TaskType("sample.task")
PLAN = PlanDefinition(
    "sample.plan",
    "start",
    (
        State("start", (Transition("read", "done", action=Call(READ.id)),)),
        State("done", terminal=Terminal.ACCEPT),
    ),
)


def session(policies=()):
    snapshot = load_configuration(
        tools=[
            SimpleNamespace(namespace="sample.tools", version="1", types=(), tools=(READ, WRITE))
        ],
        policies=[
            SimpleNamespace(namespace="sample.rules", version="1", types=(), policies=policies)
        ],
        task_types=[TASK],
    )
    result = Session(snapshot, TASK.id)
    result.install_unverified_plan(PLAN, {})
    return result


def test_ticket_correlates_exact_request_and_duplicate_result():
    run = session()
    authorization = run.before_call(CallRequest("read", READ.id, {}))
    assert authorization.allowed
    assert not run.before_call(CallRequest("another", READ.id, {})).allowed
    assert not run.before_finish().allowed
    with pytest.raises(SessionError):
        run.after_call(
            replace(authorization.ticket, request=CallRequest("wrong", READ.id, {})),
            ToolOutcome(OutcomeStatus.SUCCESS, 1),
        )
    outcome = ToolOutcome(OutcomeStatus.SUCCESS, 1)
    feedback = run.after_call(authorization.ticket, outcome)
    assert run.after_call(authorization.ticket, outcome) is feedback
    assert len(run.history) == 1
    assert run.before_finish().allowed
    with pytest.raises(SessionError, match="Conflicting"):
        run.after_call(authorization.ticket, ToolOutcome(OutcomeStatus.SUCCESS, True))


def test_before_call_policy_rejection_has_no_actual_effect_or_progress():
    rule = Policy(
        "sample.block",
        "Do not dispatch",
        (Specification("sample.block.spec", literal(False), (CheckPhase.BEFORE_CALL,)),),
    )
    run = session((rule,))
    assert not run.before_call(CallRequest("blocked", READ.id, {})).allowed
    assert run.history == ()
    assert run.frontier.configurations[0].state == "start"


def test_result_violation_survives_plan_replacement():
    rule = Policy(
        "sample.result",
        "Results must satisfy a rule",
        (Specification("sample.result.spec", literal(False), (CheckPhase.AFTER_CALL,)),),
    )
    run = session((rule,))
    ticket = run.before_call(CallRequest("read", READ.id, {})).ticket
    feedback = run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, 1))
    assert any(check.blocks for check in feedback.checks)
    run.install_unverified_plan(PLAN, {})
    assert len(run.history) == 1
    assert not run.before_finish().allowed
    assert not run.before_call(CallRequest("retry", READ.id, {})).allowed


def test_plan_acceptance_does_not_clear_completion_obligations():
    formula = Quantifier(
        QuantifierKind.ANY, "call", Field(Variable("results"), WRITE.id), literal(True)
    )
    rule = Policy(
        "sample.write_rule",
        "A write must succeed",
        (Specification("sample.write_rule.spec", formula, (CheckPhase.FINISH,)),),
    )
    run = session((rule,))
    ticket = run.before_call(CallRequest("read", READ.id, {})).ticket
    run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, 1))
    completion = run.before_finish()
    assert completion.plan_accepted
    assert not completion.policies_satisfied
    assert not completion.allowed


def test_plan_replacement_is_rejected_while_a_call_is_pending():
    run = session()
    run.before_call(CallRequest("read", READ.id, {}))
    with pytest.raises(SessionError, match="pending"):
        run.install_unverified_plan(PLAN, {})


def test_uncertain_write_blocks_further_writes_but_allows_read_only_inspection():
    run = session()
    ticket = run.before_call(CallRequest("write", WRITE.id, {})).ticket
    run.after_call(ticket, ToolOutcome(OutcomeStatus.UNCERTAIN, message="Timed out"))
    assert not run.before_call(CallRequest("write-again", WRITE.id, {})).allowed
    assert run.before_call(CallRequest("inspect", READ.id, {})).allowed
    assert not run.before_finish().allowed


def test_foreign_ticket_and_unregistered_tool_are_rejected():
    first, second = session(), session()
    ticket = first.before_call(CallRequest("read", READ.id, {})).ticket
    with pytest.raises(SessionError, match="ticket"):
        second.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, 1))
    assert second.history == ()
    assert not second.before_call(CallRequest("missing", "sample.missing", {})).allowed


def test_concurrent_hosts_cannot_obtain_two_pending_tickets():
    run = session()
    barrier = Barrier(2)

    def authorize(identifier):
        barrier.wait()
        return run.before_call(CallRequest(identifier, READ.id, {}))

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(authorize, ("a", "b")))
    assert sum(result.allowed for result in results) == 1


def test_replanning_can_recover_tracking_limits_without_erasing_history():
    from soteria.language.plans import ChoiceMode

    run = Session(session().snapshot, TASK.id, frontier_limit=1)
    plan = PlanDefinition(
        "sample.alternatives",
        "start",
        (
            State(
                "start",
                (
                    Transition("left", "left", action=Call(READ.id)),
                    Transition("right", "right", action=Call(READ.id)),
                ),
                ChoiceMode.NONDETERMINISTIC,
            ),
            State("left", terminal=Terminal.ACCEPT),
            State("right", terminal=Terminal.ACCEPT),
        ),
    )
    run.install_unverified_plan(plan, {})
    ticket = run.before_call(CallRequest("read", READ.id, {})).ticket
    run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, 1))
    assert not run.before_finish().allowed
    finished = PlanDefinition(
        "sample.recovered", "done", (State("done", terminal=Terminal.ACCEPT),)
    )
    run.install_unverified_plan(finished, {})
    assert len(run.history) == 1
    assert run.before_finish().allowed
