from dataclasses import replace

from test_dafny_plans import runner as base_runner

from examples.airline.application import make_engine
from examples.airline.plans import INSPECT
from examples.airline.task import INSPECTION
from soteria.agent import Agent, StopReason
from soteria.agent.protocol import (
    AgentLimits,
    DecisionResponse,
    RepairPlan,
    Replan,
    SelectAction,
    SelectPlan,
)
from soteria.authoring import literal
from soteria.language.plan_encoding import plan_data
from soteria.language.values import fingerprint
from soteria.planning import PlanPatch
from soteria.telemetry import ModelCallKind, TokenUsage

INPUTS = {"reservation": "R1"}


class Provider:
    def __init__(self, decisions):
        self.decisions = iter(decisions)

    def decide(self, observation):
        decision = next(self.decisions, None)
        if decision is None:
            decision = SelectAction(observation.view["actions"][0]["id"])
        return DecisionResponse(decision, TokenUsage(10, 2))


def test_select_registered_plan_verifies_it_without_retransmitting_the_body():
    engine, _ = make_engine(dafny=base_runner.__wrapped__())
    run = engine.start_session(INSPECTION.id, INPUTS)
    result = Agent(engine, Provider([SelectPlan(INSPECT.id, INPUTS)])).run(run)
    assert result.reason == StopReason.COMPLETE, result.message
    assert run.proof_applicable
    assert [call.kind for call in result.metrics.model_calls] == [
        ModelCallKind.PLANNING,
        ModelCallKind.EXECUTION,
    ]


def test_focused_repair_rechecks_all_obligations_and_preserves_usage_accounting():
    engine, _ = make_engine(dafny=base_runner.__wrapped__())
    run = engine.start_session(INSPECTION.id, INPUTS)
    state = next(
        state
        for state in INSPECT.states
        if any(edge.action is not None for edge in state.transitions)
    )
    broken = replace(
        state, transitions=tuple(replace(edge, guard=literal(False)) for edge in state.transitions)
    )
    invalid = replace(
        INSPECT, states=tuple(broken if item.id == state.id else item for item in INSPECT.states)
    )
    patch = PlanPatch(fingerprint(plan_data(invalid)), (state,))
    result = Agent(engine, Provider([Replan(invalid, INPUTS), RepairPlan(patch)])).run(run)
    assert result.reason == StopReason.COMPLETE, result.message
    assert run.proof_applicable and run.plan.states == INSPECT.states
    assert [call.kind for call in result.metrics.model_calls] == [
        ModelCallKind.PLANNING,
        ModelCallKind.REPAIR,
        ModelCallKind.EXECUTION,
    ]
    assert sum(call.usage.total for call in result.metrics.model_calls) == 36


def test_stale_patch_spends_repair_allowance_without_changing_installed_plan():
    engine, _ = make_engine(dafny=base_runner.__wrapped__())
    run = engine.start_session(INSPECTION.id, INPUTS)
    stale = PlanPatch("stale", (INSPECT.states[0],))
    result = Agent(
        engine,
        Provider([SelectPlan(INSPECT.id, INPUTS), RepairPlan(stale)]),
        limits=AgentLimits(turns=2, replans=2),
    ).run(run)
    assert result.reason == StopReason.LIMIT
    assert run.plan == INSPECT and run.history == ()
    assert result.metrics.model_calls[-1].kind == ModelCallKind.REPAIR


def test_unproved_candidate_feedback_fits_the_budget_and_names_the_failure():
    engine, _ = make_engine(dafny=base_runner.__wrapped__())
    run = engine.start_session(INSPECTION.id, INPUTS)
    state = next(
        state
        for state in INSPECT.states
        if any(edge.action is not None for edge in state.transitions)
    )
    broken = replace(
        state, transitions=tuple(replace(edge, guard=literal(False)) for edge in state.transitions)
    )
    invalid = replace(
        INSPECT, states=tuple(broken if item.id == state.id else item for item in INSPECT.states)
    )
    seen = []

    class Recording(Provider):
        def decide(self, observation):
            seen.append(observation.feedback)
            return super().decide(observation)

    patch = PlanPatch(fingerprint(plan_data(invalid)), (state,))
    result = Agent(engine, Recording([Replan(invalid, INPUTS), RepairPlan(patch)])).run(run)
    assert result.reason == StopReason.COMPLETE, result.message
    # The default 512-token feedback page carries the value itself, not an expansion stub.
    feedback = seen[1].data["value"]
    assert not feedback["proved"] and not feedback["installed"]
    assert feedback["failure_count"] >= 1 and feedback["diagnostics"] == ""
    failure = feedback["failures"][0]
    assert (failure["kind"], failure["subject"]) == ("nonblocking", state.id)
    assert failure["source_state"] == state.id
    assert seen[2].data["value"]["proved"] and seen[2].data["value"]["failures"] == ()
