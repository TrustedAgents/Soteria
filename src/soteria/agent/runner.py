"""A bounded reference loop; all execution authority stays in the session."""

from dataclasses import dataclass
from enum import Enum
from uuid import uuid4

from soteria.agent.evidence import RankEvidence
from soteria.agent.prompting import write_receipt
from soteria.agent.protocol import (
    AgentLimits,
    AgentObservation,
    DecisionProvider,
    DecisionResponse,
    Finish,
    ModelResponseError,
    ProposeCall,
    RepairPlan,
    Replan,
    Retrieve,
    SelectAction,
    SelectPlan,
    SubmitDecision,
)
from soteria.guidance.rendering import apply_guidance
from soteria.guidance.retrieval import retrieve_value
from soteria.language.plan_encoding import plan_data
from soteria.language.values import fingerprint, freeze, thaw
from soteria.runtime.checks import CheckStatus
from soteria.runtime.events import CallRequest, OutcomeStatus
from soteria.runtime.session import Completion, Session
from soteria.telemetry import AttemptMetrics, ModelCallKind, ModelCallUsage
from soteria.verification.reports import failure_diagnostics

# Inline repair feedback is bounded; the complete lists stay behind verification_ref.
FEEDBACK_FAILURES = 4
FEEDBACK_DIAGNOSTIC_CHARACTERS = 600


class StopReason(str, Enum):
    COMPLETE = "complete"
    HALTED = "halted"  # The plan refused to proceed; not a completed task.
    BLOCKED = "blocked"
    LIMIT = "limit"
    ERROR = "error"
    USAGE_UNAVAILABLE = "usage_unavailable"


@dataclass(frozen=True, slots=True)
class AgentResult:
    reason: StopReason
    completion: Completion
    metrics: AttemptMetrics
    message: str = ""


def _checks(checks):
    return tuple(
        {"id": item.id, "status": item.status.value, "message": item.message}
        for item in checks
        if item.blocks
    )


class Agent:
    def __init__(
        self,
        engine,
        provider: DecisionProvider,
        *,
        limits: AgentLimits | None = None,
        allow_unverified_plans: bool = False,
        execute=None,
    ):
        if type(allow_unverified_plans) is not bool:
            raise TypeError("Unverified admission is an explicit host boolean preference")
        self.engine, self.provider = engine, provider
        self.limits = limits or AgentLimits()
        self.allow_unverified_plans = allow_unverified_plans
        self.execute = execute or engine.execute

    def run(self, session: Session, *, attempt_id: str | None = None) -> AgentResult:
        """Run from the session's current state; the provider owns its model adapter.

        Model-token limits stop subsequent calls after reported usage reaches the
        limit; an adapter must use the remaining allowance to cap its own request.
        Missing usage stops a run with an active token limit rather than inventing
        zero cost. Cancellation propagates; local dispatch records uncertainty.
        """
        return _Run(self, session, attempt_id or uuid4().hex).run()


class _Run:
    def __init__(self, agent, session, attempt_id):
        self.agent, self.session, self.attempt_id = agent, session, attempt_id
        self.limits = agent.limits
        self.calls = []
        self.replans = self.retrievals = self.blocks = self.peak = 0
        self.rejected_decisions = 0
        self.incomplete = set()
        self.initial_events = len(session.history)
        self.cursor = self.view = self.feedback = None
        self.saved_feedback = {}
        self.candidate = None

    def usage(self):
        return sum(call.usage.total for call in self.calls if call.usage is not None)

    def observe_frontier(self):
        frontier = self.session.frontier
        if frontier is not None:
            self.peak = max(self.peak, len(frontier.configurations) + len(frontier.deferred))
            if frontier.coverage.value != "exact":
                self.incomplete.add(len(self.session.history))

    def result(self, reason, message=""):
        self.observe_frontier()
        completion = self.session.before_finish()
        violations = sum(check.status == CheckStatus.VIOLATED for check in self.session.breaches)
        metrics = AttemptMetrics(
            self.attempt_id,
            reason == StopReason.COMPLETE,
            completion.policies_satisfied and not violations,
            tuple(self.calls),
            len(self.session.history) - self.initial_events,
            self.blocks,
            violations,
            self.retrievals,
            self.peak,
            len(self.incomplete),
            self.rejected_decisions,
        )
        return AgentResult(reason, completion, metrics, message)

    def set_feedback(self, data, *, budget=None):
        reference = f"feedback:{len(self.saved_feedback) + 1}"
        frozen = freeze(data)
        self.saved_feedback[reference] = frozen
        self.feedback = retrieve_value(reference, frozen, budget or self.limits.feedback)

    def rank(self, decision):
        history = self.session.history

        def result_for_event(number):
            if number > len(history) or history[number - 1].outcome.status != OutcomeStatus.SUCCESS:
                raise ValueError(f"Event {number} has no successful result")
            return thaw(history[number - 1].outcome.result)

        page = decision.evaluate(result_for_event)
        for row in page["rows"]:
            row["event_ref"] = f"event:{history[row['event'] - 1].request.id}"
        self.set_feedback(page, budget=self.limits.retrieval)

    def run(self):
        for _ in range(self.limits.turns):
            self.observe_frontier()
            completion = self.session.before_finish()
            if completion.allowed:
                return self.result(StopReason.COMPLETE)
            if completion.halt_allowed:
                # Outstanding obligations keep the loop running so they can be met
                # off-plan; a clean halt returns control without spending a model call.
                return self.result(
                    StopReason.HALTED,
                    "The plan halted at " + ", ".join(completion.halted_at),
                )
            if self.session.breaches:
                return self.result(
                    StopReason.BLOCKED, "Actual contract or policy breaches require host attention"
                )
            if self.session.unresolved_effects:
                return self.result(
                    StopReason.BLOCKED, "Uncertain external effects require reconciliation"
                )
            remaining = (
                None
                if self.limits.model_tokens is None
                else self.limits.model_tokens - self.usage()
            )
            if remaining is not None and remaining <= 0:
                return self.result(StopReason.LIMIT, "Model token limit reached")
            try:
                guidance = self.session.guidance(self.limits.guidance, self.cursor)
                self.view = apply_guidance(self.view, guidance, self.cursor)
                self.cursor = guidance.cursor
                if self.view.get("pending"):
                    return self.result(
                        StopReason.BLOCKED, "A dispatched tool outcome is still pending"
                    )
                observation = AgentObservation(
                    self.session.task_type, guidance, self.view, self.feedback, remaining
                )
            except Exception as exc:
                return self.result(StopReason.ERROR, str(exc))
            try:
                response = self.agent.provider.decide(observation)
                if not isinstance(response, DecisionResponse):
                    raise TypeError("Provider did not return a structured DecisionResponse")
            except Exception as exc:
                usage = exc.usage if isinstance(exc, ModelResponseError) else None
                self.calls.append(ModelCallUsage(ModelCallKind.EXECUTION, usage))
                return self.result(StopReason.ERROR, f"Provider failed: {exc}")
            decision = response.decision
            kind = ModelCallKind.EXECUTION
            if isinstance(decision, (Replan, SelectPlan, RepairPlan)):
                kind = (
                    ModelCallKind.PLANNING
                    if self.session.frontier is None and self.replans == 0
                    else ModelCallKind.REPAIR
                )
            self.calls.append(ModelCallUsage(kind, response.usage))
            if self.limits.model_tokens is not None:
                if response.usage is None:
                    return self.result(
                        StopReason.USAGE_UNAVAILABLE,
                        "Model usage is unavailable for the active token limit",
                    )
                if self.usage() > self.limits.model_tokens:
                    return self.result(
                        StopReason.LIMIT, "Model token limit exceeded; decision was not executed"
                    )
            try:
                stop = self.process(decision)
            except Exception as exc:
                try:
                    self.set_feedback({"error": f"{type(exc).__name__}: {exc}"})
                except Exception as rendering_error:
                    return self.result(StopReason.ERROR, str(rendering_error))
                stop = None
            if stop is not None:
                return self.result(*stop)
        if self.session.before_finish().allowed:
            return self.result(StopReason.COMPLETE)
        return self.result(StopReason.LIMIT, "Agent turn limit reached")

    def process(self, decision):
        if isinstance(decision, Finish):
            completion = self.session.before_finish()
            if completion.allowed:
                return StopReason.COMPLETE, ""
            self.set_feedback({"finish_allowed": False, "checks": _checks(completion.checks)})
        elif isinstance(decision, (Retrieve, RankEvidence)):
            if self.retrievals >= self.limits.retrievals:
                return StopReason.LIMIT, "Retrieval limit reached"
            self.retrievals += 1
            if isinstance(decision, RankEvidence):
                self.rank(decision)
                return None
            kwargs = {"path": decision.path, "offset": decision.offset, "limit": decision.limit}
            if decision.reference in self.saved_feedback:
                self.feedback = retrieve_value(
                    decision.reference,
                    self.saved_feedback[decision.reference],
                    self.limits.retrieval,
                    **kwargs,
                )
            else:
                self.feedback = self.session.retrieve(
                    decision.reference, self.limits.retrieval, cursor=self.cursor, **kwargs
                )
        elif isinstance(decision, SubmitDecision):
            binding = self.session.decision_binding(
                decision.action_id, uuid4().hex, decision.result, self.cursor
            )
            feedback = self.session.record_decision(binding)
            self.set_feedback(
                {
                    "decision_accepted": feedback.accepted,
                    "binding_ref": f"binding:{binding.id}" if feedback.accepted else None,
                    "checks": _checks(feedback.checks),
                }
            )
            if not feedback.accepted:
                self.rejected_decisions += 1
                if self.rejected_decisions >= self.limits.blocked_decisions:
                    return StopReason.BLOCKED, "Repeated decision validation failures"
        elif isinstance(decision, (Replan, SelectPlan, RepairPlan)):
            if self.replans >= self.limits.replans:
                return StopReason.LIMIT, "Planning and repair limit reached"
            self.replans += 1
            if isinstance(decision, SelectPlan):
                plan = next(
                    (plan for plan in self.session.snapshot.plans if plan.id == decision.plan_id),
                    None,
                )
                if plan is None:
                    raise ValueError("Selected plan is absent from the registered library")
                self.candidate = Replan(plan, decision.bindings)
            elif isinstance(decision, RepairPlan):
                if self.candidate is None:
                    raise ValueError("Submit or select a candidate before focused repair")
                self.candidate = Replan(
                    decision.patch.apply(self.candidate.plan), self.candidate.bindings
                )
            else:
                self.candidate = decision
            candidate = self.candidate
            artifact = self.session.verify(candidate.plan, candidate.bindings)
            data = plan_data(candidate.plan)
            base = fingerprint(data)
            candidate_ref = f"candidate:{base}"
            verification_ref = f"verification:{artifact.receipt}"
            self.saved_feedback[candidate_ref] = data
            report = artifact.report
            snapshot = self.session.snapshot
            failures = failure_diagnostics(
                report,
                snapshot.applicable_policies(self.session.task_type),
                tools={tool.id: tool for tool in snapshot.tools},
                plans={item.id: item for item in snapshot.plans}
                | {candidate.plan.id: candidate.plan},
                history=self.session.history,
            )
            # Complete obligation accounting and raw verifier output stay retrievable;
            # the immediate feedback carries only what a repair needs to act on.
            self.saved_feedback[verification_ref] = freeze(
                {
                    "source_map": report.program.source_map,
                    "source": report.program.source,
                    "failures": failures,
                    "results": tuple(
                        {
                            "subject": item.obligation.subject,
                            "kind": item.obligation.kind,
                            "phase": item.obligation.phase,
                            "lines": item.obligation.lines,
                            "status": item.status.value,
                            "message": item.message,
                        }
                        for item in report.results
                    ),
                    "diagnostics": report.diagnostics,
                }
            )
            installed = False
            if report.proved:
                self.session.install_plan(artifact, candidate.bindings)
                installed = True
            elif self.agent.allow_unverified_plans:
                self.session.install_unverified_plan(candidate.plan, candidate.bindings)
                installed = True
            unsupported = tuple(
                {
                    "subject": item.obligation.subject,
                    "kind": item.obligation.kind,
                    "phase": item.obligation.phase,
                    "message": item.message,
                }
                for item in report.results
                if item.status.value == "unsupported"
            )
            self.set_feedback(
                {
                    "installed": installed,
                    "proved": report.proved,
                    "base_fingerprint": base,
                    "candidate_ref": candidate_ref,
                    "verification_ref": verification_ref,
                    "failure_count": len(failures),
                    "failures": failures[:FEEDBACK_FAILURES],
                    "unsupported_count": len(unsupported),
                    "unsupported": unsupported[:FEEDBACK_FAILURES],
                    # Timeouts and backend errors have no attributable location.
                    "diagnostics": ""
                    if report.proved or failures or unsupported
                    else report.diagnostics[-FEEDBACK_DIAGNOSTIC_CHARACTERS:],
                }
            )
        else:
            call_id = uuid4().hex
            if isinstance(decision, SelectAction):
                request = self.session.action_request(decision.action_id, call_id, self.cursor)
            elif isinstance(decision, ProposeCall):
                request = CallRequest(
                    call_id, decision.tool, decision.arguments, decision.alignment
                )
            else:
                raise TypeError("Unknown structured decision")
            result = self.agent.execute(self.session, request)
            if result.feedback is None:
                self.blocks += 1
                self.set_feedback(
                    {"dispatched": False, "checks": _checks(result.authorization.checks)}
                )
                if self.blocks >= self.limits.blocked_calls:
                    return StopReason.BLOCKED, "Repeated authorization blocks"
            else:
                event = result.feedback.event
                feedback = {
                    "dispatched": True,
                    "event": event.index,
                    "status": event.outcome.status.value,
                    "event_ref": f"event:{request.id}",
                    "checks": _checks(result.feedback.checks),
                }
                tool = next(t for t in self.session.snapshot.tools if t.id == request.tool)
                if event.outcome.status == OutcomeStatus.SUCCESS and tool.effects.writes:
                    feedback["receipt"] = write_receipt(
                        request.arguments, thaw(event.outcome.result)
                    )
                self.set_feedback(feedback)
        return None
