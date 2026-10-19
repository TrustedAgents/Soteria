from test_decision_sessions import engine
from test_decision_validation import PLAN

from soteria.agent import Agent, StopReason
from soteria.agent.protocol import AgentLimits, DecisionResponse, SubmitDecision
from soteria.telemetry import TokenUsage


class Provider:
    def __init__(self, results):
        self.results = iter(results)
        self.observations = []

    def decide(self, observation):
        self.observations.append(observation)
        action = observation.view["actions"][0]
        return DecisionResponse(SubmitDecision(action["id"], next(self.results)), TokenUsage(10, 2))


def test_agent_uses_decision_references_and_counts_failed_attempt_tokens():
    instance = engine()
    run = instance.start_session("app.task")
    run.install_unverified_plan(PLAN, {})
    provider = Provider([1, 7])
    result = Agent(instance, provider).run(run)
    assert result.reason == StopReason.COMPLETE
    assert result.metrics.tool_calls == 0 and result.metrics.rejected_decisions == 1
    assert len(result.metrics.model_calls) == 2
    assert sum(call.usage.total for call in result.metrics.model_calls) == 24
    assert len(run.decision_bindings) == 1 and not run.history
    assert provider.observations[1].feedback.data["value"]["decision_accepted"] is False


def test_rejected_decisions_have_their_own_effort_limit_and_do_not_fake_completion():
    instance = engine()
    run = instance.start_session("app.task")
    run.install_unverified_plan(PLAN, {})
    result = Agent(instance, Provider([1, 2, 7]), limits=AgentLimits(blocked_decisions=2)).run(run)
    assert result.reason == StopReason.BLOCKED
    assert result.metrics.rejected_decisions == 2 and result.metrics.blocks == 0
    assert not run.decision_bindings and not run.before_finish().allowed
