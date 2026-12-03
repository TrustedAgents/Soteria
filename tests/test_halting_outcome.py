"""A plan that halts has refused to proceed: distinct from progress and from acceptance."""

from dataclasses import replace
from types import SimpleNamespace

from soteria import Effects, Policy, Specification, TaskType, ToolDefinition, load_configuration
from soteria.agent import Agent, StopReason
from soteria.agent.protocol import AgentLimits, DecisionResponse, Finish
from soteria.guidance.tracker import DeferredAlignment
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
from soteria.language.plans import (
    Call,
    ChoiceMode,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import Primitive, RecordType
from soteria.language.values import thaw
from soteria.runtime.events import Alignment, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.replay import replay_session
from soteria.runtime.session import Session

READ = ToolDefinition("sample.read", RecordType(), Primitive.INT, effects=Effects(("data",), ()))
WRITE = ToolDefinition("sample.write", RecordType(), Primitive.UNIT, effects=Effects((), ("log",)))
TASK = TaskType("sample.task")
POSITIVE = Operation(Operator.GT, (Variable("x"), literal(0)))
# Read a value; accept when it is positive, otherwise refuse.
PLAN = PlanDefinition(
    "sample.guarded",
    "start",
    (
        State("start", (Transition("read", "route", action=Call(READ.id, (), "x")),)),
        State(
            "route",
            (Transition("permitted", "done", POSITIVE), Transition("denied", "refused")),
        ),
        State("done", terminal=Terminal.ACCEPT),
        State("refused", terminal=Terminal.HALT),
    ),
    variables=RecordType((("x", Primitive.INT),)),
)
# One alternative refuses immediately; the other still has a step to take.
MIXED = PlanDefinition(
    "sample.mixed",
    "start",
    (
        State(
            "start",
            (Transition("refuse", "refused"), Transition("proceed", "work")),
            ChoiceMode.NONDETERMINISTIC,
        ),
        State("work", (Transition("read", "done", action=Call(READ.id)),)),
        State("done", terminal=Terminal.ACCEPT),
        State("refused", terminal=Terminal.HALT),
    ),
)


def configuration(policies=()):
    return load_configuration(
        tools=[
            SimpleNamespace(namespace="sample.tools", version="1", types=(), tools=(READ, WRITE))
        ],
        policies=[
            SimpleNamespace(namespace="sample.rules", version="1", types=(), policies=policies)
        ],
        task_types=[TASK],
    )


def session(plan=PLAN, policies=()):
    run = Session(configuration(policies), TASK.id)
    run.install_unverified_plan(plan, {})
    return run


def call(run, identifier, tool, result=None, alignment=Alignment.AUTO):
    ticket = run.before_call(CallRequest(identifier, tool.id, {}, alignment)).ticket
    return run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, result))


def view(run):
    cursor = run.guidance(100000).cursor
    return thaw(run.retrieve("snapshot", 100000, cursor=cursor).data["value"])


def test_halted_plan_is_reported_as_a_refusal_not_as_progress_or_acceptance():
    run = session()
    before = run.before_finish()
    assert not before.halted and not before.halt_allowed and not before.allowed
    call(run, "read", READ, 0)
    completion = run.before_finish()
    assert completion.halted_at == ("refused",)
    assert completion.halted and completion.halt_allowed
    assert not completion.plan_accepted and not completion.allowed
    assert completion.witness is None
    (acceptance,) = [check for check in completion.checks if check.id == "plan.acceptance"]
    assert acceptance.blocks and "halted at refused" in acceptance.message
    guidance = view(run)
    assert guidance["halted"] and not guidance["finish_allowed"]
    assert guidance["actions"] == [] and guidance["remaining"]["halted_at"] == ["refused"]


def test_accepting_path_is_not_halted():
    run = session()
    call(run, "read", READ, 1)
    completion = run.before_finish()
    assert completion.allowed and not completion.halted and completion.halted_at == ()
    assert not view(run)["halted"]


def test_outstanding_completion_policy_prevents_a_clean_halt_until_it_is_met():
    formula = Quantifier(
        QuantifierKind.ANY, "call", Field(Variable("results"), WRITE.id), literal(True)
    )
    rule = Policy(
        "sample.audit",
        "Every session records an audit entry",
        (Specification("sample.audit.spec", formula, (CheckPhase.FINISH,)),),
    )
    run = session(policies=(rule,))
    call(run, "read", READ, 0)
    completion = run.before_finish()
    assert completion.halted and not completion.policies_satisfied
    assert not completion.halt_allowed
    call(run, "audit", WRITE, alignment=Alignment.OFF_PLAN)
    assert run.before_finish().halt_allowed


def test_breach_prevents_a_clean_halt():
    rule = Policy(
        "sample.result",
        "Results must satisfy a rule",
        (Specification("sample.result.spec", literal(False), (CheckPhase.AFTER_CALL,)),),
    )
    run = session(policies=(rule,))
    call(run, "read", READ, 0)
    completion = run.before_finish()
    assert not completion.halt_allowed and not completion.allowed


def test_an_alternative_that_can_still_proceed_is_not_a_halt():
    run = session(MIXED)
    states = {item.state for item in run.frontier.configurations}
    assert states == {"refused", "work"}
    assert not run.before_finish().halted
    call(run, "read", READ, 1)
    completion = run.before_finish()
    assert completion.allowed and not completion.halted


def test_unresolved_alignment_is_not_a_halt():
    run = session()
    call(run, "read", READ, 0)
    tracker = run._tracker
    assert tracker.completion().halted == ("refused",)
    tracker.state = replace(
        tracker.state, deferred=(DeferredAlignment(tracker.state.configurations[0], ()),)
    )
    assert tracker.completion().halted == ()
    assert not run.before_finish().halted


def test_halt_survives_checkpoint_and_replay():
    run = session()
    call(run, "read", READ, 0)
    restored = replay_session(run.snapshot, run.checkpoint(), task_type=TASK.id)
    assert restored.before_finish().halted_at == ("refused",)
    assert restored.before_finish().halt_allowed


def test_reference_agent_stops_on_a_clean_halt_without_a_model_call():
    run = session()
    call(run, "read", READ, 0)
    calls = []

    class Provider:
        def decide(self, observation):
            calls.append(observation)
            return DecisionResponse(Finish())

    engine = SimpleNamespace(execute=lambda *args: None)
    result = Agent(engine, Provider(), limits=AgentLimits(turns=6, model_tokens=None)).run(run)
    assert result.reason == StopReason.HALTED and "refused" in result.message
    assert calls == [] and not result.metrics.completed
    assert result.completion.halt_allowed and not result.completion.allowed
