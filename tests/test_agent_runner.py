import os
import shutil

import pytest

from examples.contact_workflow import TASK, delivery_plan, make_engine
from soteria.adapters.execution import ExecutionResult
from soteria.agent import Agent, StopReason
from soteria.agent.protocol import (
    AgentLimits,
    DecisionResponse,
    Finish,
    ModelResponseError,
    ProposeCall,
    Replan,
    Retrieve,
    SelectAction,
)
from soteria.language.plans import Call, PlanDefinition, State, Terminal, Transition
from soteria.runtime.events import OutcomeStatus, ToolOutcome
from soteria.telemetry import ModelCallKind, TokenUsage, UsageSource

INPUTS = {"recipient": "Ada", "message": "Hello"}


class GreedyProvider:
    def __init__(self):
        self.observations = []

    def decide(self, observation):
        self.observations.append(observation)
        decision = SelectAction(observation.view["actions"][0]["id"])
        return DecisionResponse(
            decision, TokenUsage(len(observation.prompt) // 4, 10, source=UsageSource.ESTIMATED)
        )


class ConstantProvider:
    def __init__(self, decision, usage=TokenUsage(10, 2)):
        self.decision, self.usage = decision, usage

    def decide(self, observation):
        return DecisionResponse(self.decision, self.usage)


def session(installed=True):
    engine, sent = make_engine()
    run = engine.start_session(TASK.id, INPUTS)
    if installed:
        run.install_unverified_plan(delivery_plan(), INPUTS)
    return engine, run, sent


def test_reference_loop_uses_action_refs_and_stops_without_an_extra_completion_call():
    engine, run, sent = session()
    provider = GreedyProvider()
    result = Agent(engine, provider).run(run)
    assert result.reason == StopReason.COMPLETE
    assert result.completion.allowed and len(sent) == 1
    assert len(provider.observations) == len(result.metrics.model_calls) == 2
    assert result.metrics.tool_calls == 2 and result.metrics.peak_frontier == 2
    assert result.metrics.completed and result.metrics.conformant
    assert (
        provider.observations[1].remaining_model_tokens
        < provider.observations[0].remaining_model_tokens
    )


@pytest.mark.parametrize(
    "usage,reason", [(None, StopReason.USAGE_UNAVAILABLE), (TokenUsage(100, 1), StopReason.LIMIT)]
)
def test_unknown_or_over_budget_usage_does_not_authorize_the_returned_decision(usage, reason):
    engine, run, sent = session()
    provider = ConstantProvider(ProposeCall("contact.lookup", {"name": "Ada"}), usage)
    result = Agent(engine, provider, limits=AgentLimits(model_tokens=50)).run(run)
    assert result.reason == reason and not result.metrics.completed
    assert run.history == () and sent == []
    assert len(result.metrics.model_calls) == 1


def test_turn_limit_and_premature_finish_do_not_claim_completion():
    engine, run, _ = session()
    result = Agent(engine, ConstantProvider(Finish()), limits=AgentLimits(turns=2)).run(run)
    assert result.reason == StopReason.LIMIT and not result.completion.allowed
    assert len(result.metrics.model_calls) == 2 and not result.metrics.tool_calls


def test_repeated_policy_rejections_are_bounded_and_keep_tool_history_empty():
    engine, run, sent = session()
    provider = ConstantProvider(
        ProposeCall("contact.email", {"address": "wrong@example.test", "message": "Hello"})
    )
    result = Agent(engine, provider, limits=AgentLimits(blocked_calls=2)).run(run)
    assert result.reason == StopReason.BLOCKED and result.metrics.blocks == 2
    assert len(result.metrics.model_calls) == 2
    assert run.history == () and sent == []


def test_retrieval_limits_are_accounted_without_extra_tool_executions():
    engine, run, _ = session()
    result = Agent(
        engine,
        ConstantProvider(Retrieve("task", path=("recipient",))),
        limits=AgentLimits(retrievals=1),
    ).run(run)
    assert result.reason == StopReason.LIMIT
    assert result.metrics.retrievals == 1 and len(result.metrics.model_calls) == 2
    assert run.history == ()


def test_provider_errors_keep_missing_usage_explicit():
    engine, run, _ = session()

    class FailingProvider:
        def decide(self, observation):
            raise RuntimeError("Connection lost")

    result = Agent(engine, FailingProvider()).run(run)
    assert result.reason == StopReason.ERROR
    assert result.metrics.model_calls[0].usage is None


def test_unusable_response_retains_reported_usage_without_authorizing_any_action():
    engine, run, sent = session()
    usage = TokenUsage(100, 75, cached_input_tokens=50)

    class InvalidProvider:
        def decide(self, observation):
            raise ModelResponseError("Response was incomplete", usage)

    result = Agent(engine, InvalidProvider()).run(run)
    assert result.reason == StopReason.ERROR
    assert result.metrics.model_calls[0].usage == usage
    assert len(result.metrics.model_calls) == 1
    assert run.history == () and sent == []


def test_pending_external_dispatch_does_not_spend_more_model_calls():
    engine, run, _ = session()

    def execute(session, request):
        session.before_call(request)
        raise TimeoutError("Host callback is pending")

    result = Agent(engine, GreedyProvider(), execute=execute).run(run)
    assert result.reason == StopReason.BLOCKED
    assert len(result.metrics.model_calls) == 1 and run.history == ()
    assert not run.before_finish().allowed


def test_model_requested_plan_is_verified_before_installation():
    if not (os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")):
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    engine, run, sent = session(installed=False)

    class PlanningProvider(GreedyProvider):
        def decide(self, observation):
            if observation.view["coverage"] == "unavailable":
                return DecisionResponse(Replan(delivery_plan(), INPUTS), TokenUsage(100, 50))
            return super().decide(observation)

    result = Agent(engine, PlanningProvider()).run(run)
    assert result.reason == StopReason.COMPLETE, result.message
    assert run.proof_applicable and len(sent) == 1
    assert result.metrics.model_calls[0].kind == ModelCallKind.PLANNING


def test_failed_planning_and_repairs_never_install_a_model_supplied_proof_claim():
    engine, run, _ = session(installed=False)
    plan = PlanDefinition(
        "contact.invalid",
        "start",
        (
            State("start", (Transition("bad", "done", action=Call("contact.missing")),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
    )
    result = Agent(engine, ConstantProvider(Replan(plan)), limits=AgentLimits(replans=1)).run(run)
    assert result.reason == StopReason.LIMIT
    assert run.frontier is None and run.history == ()
    assert [call.kind for call in result.metrics.model_calls] == [
        ModelCallKind.PLANNING,
        ModelCallKind.REPAIR,
    ]


def test_uncertain_writes_stop_without_spending_model_calls_on_unsafe_retries():
    engine, run, _ = session()

    def execute(session, request):
        if request.tool == "contact.lookup":
            return engine.execute(session, request)
        authorization = session.before_call(request)
        feedback = session.after_call(authorization.ticket, ToolOutcome(OutcomeStatus.UNCERTAIN))
        return ExecutionResult(authorization, feedback)

    result = Agent(engine, GreedyProvider(), execute=execute).run(run)
    assert result.reason == StopReason.BLOCKED
    assert len(result.metrics.model_calls) == 2 and result.metrics.tool_calls == 2
    assert run.unresolved_effects and not result.completion.allowed
