"""Serialized, mediated sessions shared by local and external tool execution."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import wraps
from threading import RLock
from uuid import uuid4

from soteria.guidance.controller import GuidanceController
from soteria.guidance.explanations import halt_reason, halt_sentence
from soteria.guidance.machine import PlanMachine, TrackingError
from soteria.guidance.reconciliation import CheckedBinding, historical_target, replay_progress
from soteria.guidance.rendering import Guidance, TokenBudget
from soteria.guidance.retrieval import RetrievedValue, retrieve_value
from soteria.guidance.tracker import (
    Acceptance,
    FrontierState,
    FrontierTracker,
    PreparedCall,
    TrackingCoverage,
)
from soteria.interfaces.configuration import ConfigurationSnapshot
from soteria.interfaces.policies import CheckPhase, policy_data
from soteria.interfaces.tools import tool_data
from soteria.language.compilation import CompiledPlan
from soteria.language.encoding import expression_data
from soteria.language.plan_encoding import decision_data, plan_data
from soteria.language.plans import PlanDefinition
from soteria.language.types import conforms
from soteria.language.values import FrozenMap, fingerprint, freeze, value_equal
from soteria.planning.catalog import plan_interface, planning_catalog
from soteria.runtime.checkpoints import SessionCheckpoint, capture_checkpoint, ticket_data
from soteria.runtime.checks import (
    CheckResult,
    CheckStatus,
    PolicyChecker,
    check_outcome,
    check_precondition,
)
from soteria.runtime.decisions import DecisionBinding, decision_binding_data
from soteria.runtime.events import (
    Alignment,
    CallEvent,
    CallRequest,
    OutcomeStatus,
    ToolOutcome,
    event_data,
)
from soteria.runtime.evidence import EvidenceError, resolve_evidence
from soteria.runtime.historical import (
    HistoricalBinding,
    HistoricalValidity,
    checker_identity,
    historical_data,
)
from soteria.runtime.provenance import EvidenceExpression
from soteria.verification.service import PlanArtifact, VerificationService


class SessionError(ValueError):
    pass


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return call


@dataclass(frozen=True, slots=True)
class CallTicket:
    id: str
    session_id: str
    request: CallRequest
    index: int
    plan_revision: int


@dataclass(frozen=True, slots=True)
class Authorization:
    ticket: CallTicket | None
    checks: tuple[CheckResult, ...]

    @property
    def allowed(self) -> bool:
        return self.ticket is not None


@dataclass(frozen=True, slots=True)
class CallFeedback:
    event: CallEvent
    checks: tuple[CheckResult, ...]
    frontier: FrontierState


@dataclass(frozen=True, slots=True)
class DecisionFeedback:
    accepted: bool
    checks: tuple[CheckResult, ...]
    frontier: FrontierState | None


@dataclass(frozen=True, slots=True)
class ReconciliationFeedback:
    accepted: bool
    checks: tuple[CheckResult, ...]
    frontier: FrontierState | None


@dataclass(frozen=True, slots=True)
class Completion:
    plan_accepted: bool
    policies_satisfied: bool
    checks: tuple[CheckResult, ...]
    witness: Acceptance | None
    path_issues: tuple[str, ...] = ()
    # Compiled halting states when every tracked path ended in one. A halt is a
    # refusal to proceed, never plan acceptance or task completion.
    halted_at: tuple[str, ...] = ()
    # For each halted path, the test that sent it there, when there is one.
    halt_reasons: tuple[FrozenMap, ...] = ()

    @property
    def allowed(self) -> bool:
        return (
            self.plan_accepted
            and self.policies_satisfied
            and not any(c.blocks for c in self.checks)
        )

    @property
    def halted(self) -> bool:
        return bool(self.halted_at)

    @property
    def halt_allowed(self) -> bool:
        """The plan refused to proceed and nothing else is outstanding.

        Breaches, uncertain effects, a pending call, and unmet completion
        policies still block: a halt after a write that needs a readback is not
        a clean refusal.
        """
        return self.halted and self.policies_satisfied


class Session:
    def __init__(
        self,
        snapshot: ConfigurationSnapshot,
        task_type: str,
        context: object = None,
        *,
        frontier_limit: int = 1024,
        verification: VerificationService | None = None,
        historical_checker=None,
    ):
        if type(frontier_limit) is not int or frontier_limit < 1:
            raise ValueError("Frontier limit must be a positive integer")
        self._lock = RLock()
        self._frontier_limit = frontier_limit
        self._historical_checker = historical_checker
        self._historical_checker_identity = checker_identity(historical_checker)
        self._historical_bindings: list[FrozenMap] = []
        self._historical_ids: dict[str, str] = {}
        self._snapshot = snapshot
        self._verification = verification or VerificationService(snapshot)
        if self._verification.snapshot.fingerprint != snapshot.fingerprint:
            raise SessionError("Verification service uses a different configuration")
        self._artifact: PlanArtifact | None = None
        self._proof_applicable = False
        self._task_type = task_type
        self._context = freeze({} if context is None else context)
        task = snapshot.task(task_type)
        if not conforms(self._context, task.context):
            raise SessionError("Task context does not match its declared schema")
        self._id = uuid4().hex
        self._view_revision = 0
        self._guidance = GuidanceController(self._id)
        self._tools = {tool.id: tool for tool in snapshot.tools}
        self._history: list[CallEvent] = []
        self._policy_checker = PolicyChecker(snapshot, task_type, self._context)
        self._journal: list[FrozenMap] = []
        self._decision_bindings: list[FrozenMap] = []
        self._decisions: dict[str, tuple[str, DecisionFeedback]] = {}
        self._tracker: FrontierTracker | None = None
        self._compiled: CompiledPlan | None = None
        self._source_plan: PlanDefinition | None = None
        self._plan_revision = 0
        self._pending: tuple[CallTicket, PreparedCall] | None = None
        self._completed: dict[str, tuple[CallTicket, str, CallFeedback]] = {}
        self._breaches: list[CheckResult] = []
        self._uncertain: list[CheckResult] = []

    @property
    def snapshot(self) -> ConfigurationSnapshot:
        return self._snapshot

    @_serialized
    def checkpoint(self) -> SessionCheckpoint:
        """Capture complete state and replay input; store only in host-trusted storage."""
        return capture_checkpoint(self)

    @property
    def context(self) -> FrozenMap:
        return self._context

    @property
    def task_type(self) -> str:
        return self._task_type

    @property
    @_serialized
    def history(self) -> tuple[CallEvent, ...]:
        return tuple(self._history)

    @property
    @_serialized
    def decision_bindings(self) -> tuple[FrozenMap, ...]:
        return tuple(self._decision_bindings)

    @property
    @_serialized
    def breaches(self) -> tuple[CheckResult, ...]:
        return tuple(self._breaches)

    @property
    @_serialized
    def unresolved_effects(self) -> tuple[CheckResult, ...]:
        return tuple(self._uncertain)

    @property
    @_serialized
    def frontier(self) -> FrontierState | None:
        return None if self._tracker is None else self._tracker.state

    @property
    @_serialized
    def compilation(self) -> CompiledPlan | None:
        return self._compiled

    @property
    @_serialized
    def plan(self) -> PlanDefinition | None:
        return self._source_plan

    def _guidance_view(self):
        return self._guidance.build(
            self._tracker,
            self._view_revision,
            self._pending is not None,
            self._proof_applicable,
            self.before_finish(),
            None if not self._history else f"event:{self._history[-1].request.id}",
            resolve_recipe=lambda recipe: resolve_evidence(recipe, self._tools, self.history),
            compiled=self._compiled,
            task_description=self.snapshot.task(self.task_type).description,
            postcondition=None
            if self._source_plan is None
            else expression_data(self._source_plan.contract.ensures),
            completion_obligations=tuple(
                {
                    "policy": policy.id,
                    "rule": policy.rule,
                    "specifications": tuple(
                        spec.id
                        for spec in policy.specifications
                        if CheckPhase.FINISH in spec.phases
                    ),
                }
                for policy in self.snapshot.applicable_policies(self.task_type)
            ),
        )

    @_serialized
    def guidance(self, budget: TokenBudget | int = 1024, cursor: str | None = None) -> Guidance:
        budget = TokenBudget(budget) if type(budget) is int else budget
        if not isinstance(budget, TokenBudget):
            raise TypeError("Guidance requires a TokenBudget or positive integer")
        return self._guidance.renderer.render(self._guidance_view(), budget, cursor)

    @_serialized
    def action_request(self, action_id: str, call_id: str, cursor: str) -> CallRequest:
        """Resolve a current proposal; the resulting request still needs authorization."""
        self._guidance_view()
        return self._guidance.request(action_id, call_id, cursor)

    @_serialized
    def derive_call(
        self,
        call_id: str,
        tool: str,
        recipe: EvidenceExpression,
        alignment: Alignment = Alignment.AUTO,
    ) -> CallRequest:
        """Construct arguments from evidence; authorization rechecks current freshness."""
        resolved = resolve_evidence(recipe, self._tools, self.history)
        return CallRequest(call_id, tool, resolved.value, alignment, recipe)

    @_serialized
    def decision_binding(
        self, action_id: str, binding_id: str, result: object, cursor: str
    ) -> DecisionBinding:
        self._guidance_view()
        return self._guidance.decision_binding(action_id, binding_id, result, cursor)

    @_serialized
    def retrieve(
        self,
        reference: str,
        budget: TokenBudget | int = 1024,
        *,
        cursor: str | None = None,
        path: tuple[str | int, ...] = (),
        offset: int | None = None,
        limit: int | None = None,
    ) -> RetrievedValue:
        budget = TokenBudget(budget) if type(budget) is int else budget
        if not isinstance(budget, TokenBudget):
            raise TypeError("Retrieval requires a TokenBudget or positive integer")
        if reference == "task":
            value = self._context
        elif reference == "plans":
            value = planning_catalog(self.snapshot, self.task_type)
        elif reference == "policies":
            value = freeze(
                tuple(
                    {
                        "id": policy.id,
                        "rule": policy.rule,
                        "specifications": tuple(spec.id for spec in policy.specifications),
                        "definition_ref": f"policy:{policy.id}",
                    }
                    for policy in self.snapshot.applicable_policies(self.task_type)
                )
            )
        elif reference.startswith(("plan:", "plan-interface:", "policy:", "tool:")):
            kind, identifier = reference.split(":", 1)
            definitions, encode = {
                "plan": (self.snapshot.plans, plan_data),
                "plan-interface": (self.snapshot.plans, plan_interface),
                "policy": (self.snapshot.applicable_policies(self.task_type), policy_data),
                "tool": (self.snapshot.tools, tool_data),
            }[kind]
            definition = next((item for item in definitions if item.id == identifier), None)
            if definition is None:
                raise SessionError("Definition reference is absent from this task configuration")
            value = encode(definition)
        elif reference.startswith("event:"):
            call_id = reference[len("event:") :]
            event = next((event for event in self._history if event.request.id == call_id), None)
            if event is None:
                raise SessionError("Evidence reference does not name a recorded call")
            value = event_data(event)
        elif reference.startswith("binding:"):
            identifier = reference[len("binding:") :]
            value = next(
                (item for item in self._decision_bindings if item["binding"]["id"] == identifier),
                None,
            )
            if value is None:
                raise SessionError("Evidence reference does not name a recorded decision")
        elif reference.startswith("decision:"):
            self._guidance_view()
            self._guidance.require_current(cursor)
            identifier = reference[len("decision:") :]
            spec = (
                None if self._tracker is None else self._tracker.machine.decisions.get(identifier)
            )
            if spec is None:
                raise SessionError("Decision specification is not in the current plan")
            value = decision_data(spec)
        else:
            self._guidance_view()
            value = self._guidance.resolve(reference, cursor)
        return retrieve_value(reference, value, budget, path=path, offset=offset, limit=limit)

    @_serialized
    def verify(self, plan: PlanDefinition, bindings: object = None) -> PlanArtifact:
        if self._pending is not None:
            raise SessionError("Cannot verify against history while a call is pending")
        return self._verification.verify(
            plan, self._task_type, {} if bindings is None else bindings, self._context, self.history
        )

    @property
    @_serialized
    def proof_applicable(self) -> bool:
        """Whether execution has stayed within the installed conditional proof."""
        return self._proof_applicable

    @_serialized
    def install_plan(self, artifact: PlanArtifact, bindings: object = None) -> None:
        bindings = {} if bindings is None else bindings
        self._verification.validate(
            artifact, self._task_type, bindings, self._context, self.history
        )
        self._install_plan(artifact.plan, bindings, artifact)

    @_serialized
    def install_unverified_plan(self, plan: PlanDefinition, bindings: object) -> None:
        """Explicitly admit structurally valid guidance without claiming a static proof.

        Every actual call remains subject to runtime contracts and policies. A
        verified-artifact admission API validates the proof's exact premises.
        """
        self._install_plan(plan, bindings)

    def _install_plan(self, plan, bindings, artifact=None):
        if self._pending is not None:
            raise SessionError("Cannot replace a plan while a call is pending")
        bindings = freeze(bindings)
        compiled = self._verification.compilation.compile(plan)
        tracker = FrontierTracker(
            PlanMachine(
                compiled.plan,
                self._tools,
                limit=self._frontier_limit,
                argument_snapshots=compiled.argument_snapshots,
            ),
            bindings,
            history=self.history,
        )
        self._tracker = tracker
        self._compiled, self._source_plan = compiled, plan
        self._plan_revision += 1
        self._view_revision += 1
        self._artifact = artifact
        self._proof_applicable = artifact is not None
        self._journal.append(
            freeze(
                {
                    "kind": "install",
                    "plan": plan_data(plan),
                    "bindings": freeze(bindings),
                    "verified": artifact is not None,
                }
            )
        )

    @_serialized
    def before_call(self, request: CallRequest) -> Authorization:
        if not isinstance(request, CallRequest):
            raise TypeError("Expected a CallRequest")
        checks = []
        if request.derivation is not None:
            try:
                resolved = resolve_evidence(request.derivation, self._tools, self.history)
                if not value_equal(resolved.value, request.arguments):
                    raise EvidenceError("Supplied arguments differ from their derivation")
                # Dispatch the materialized value, rather than trusting a claimed source label.
                request = replace(request, arguments=resolved.value)
            except EvidenceError as exc:
                checks.append(CheckResult("call.derivation", CheckStatus.UNCHECKABLE, str(exc)))
        if self._pending is not None:
            checks.append(
                CheckResult("session.pending", CheckStatus.PENDING, "A call is already pending")
            )
        if self._tracker is None:
            checks.append(
                CheckResult(
                    "plan.missing", CheckStatus.UNCHECKABLE, "Install a plan before dispatch"
                )
            )
        elif self._tracker.state.coverage != TrackingCoverage.EXACT:
            checks.append(
                CheckResult("plan.tracking", CheckStatus.UNCHECKABLE, self._tracker.state.issue)
            )
        if any(event.request.id == request.id for event in self._history):
            checks.append(
                CheckResult("call.duplicate", CheckStatus.ERROR, "Call ID was already executed")
            )
        checks.extend(self._breaches)
        tool = self._tools.get(request.tool)
        if tool is None:
            checks.append(CheckResult("call.tool", CheckStatus.ERROR, "Tool is not registered"))
        else:
            checks.append(check_precondition(tool, request.arguments))
            if tool.effects.writes:
                checks.extend(self._uncertain)
        if any(check.blocks for check in checks):
            return Authorization(None, tuple(checks))
        checks.extend(self._policy_checker.check_current(CheckPhase.BEFORE_CALL, pending=request))
        if any(check.blocks for check in checks):
            return Authorization(None, tuple(checks))
        try:
            prepared = self._tracker.prepare(request)
        except TrackingError as exc:
            return Authorization(
                None, tuple(checks) + (CheckResult("plan.alignment", CheckStatus.ERROR, str(exc)),)
            )
        ticket = CallTicket(
            uuid4().hex, self._id, request, len(self._history) + 1, self._plan_revision
        )
        self._pending = ticket, prepared
        self._view_revision += 1
        self._journal.append(freeze({"kind": "authorize", "ticket": ticket_data(ticket)}))
        return Authorization(ticket, tuple(checks))

    @_serialized
    def record_decision(self, binding: DecisionBinding) -> DecisionFeedback:
        if not isinstance(binding, DecisionBinding):
            raise TypeError("Expected an explicit DecisionBinding")
        digest = fingerprint(decision_binding_data(binding))
        previous = self._decisions.get(binding.id)
        if previous is not None:
            if previous[0] != digest:
                raise SessionError("Conflicting duplicate decision binding")
            return previous[1]
        checks = list(self._breaches) + list(self._uncertain)
        if self._pending is not None:
            checks.append(
                CheckResult("session.pending", CheckStatus.PENDING, "A tool outcome is pending")
            )
        if self._tracker is None:
            checks.append(
                CheckResult(
                    "plan.missing",
                    CheckStatus.UNCHECKABLE,
                    "Install a plan before submitting decisions",
                )
            )
        if any(check.blocks for check in checks):
            return DecisionFeedback(False, tuple(checks), self.frontier)
        try:
            frontier = self._tracker.record_decision(binding)
        except TrackingError as exc:
            return DecisionFeedback(
                False,
                (CheckResult(f"decision.{exc.code}", CheckStatus.ERROR, str(exc)),),
                self.frontier,
            )
        self._decision_bindings.append(
            freeze(
                {
                    "plan_revision": self._plan_revision,
                    "after_call_index": len(self._history),
                    "binding": decision_binding_data(binding),
                }
            )
        )
        self._journal.append(
            freeze({"kind": "decision", "binding": decision_binding_data(binding)})
        )
        self._view_revision += 1
        if frontier.coverage != TrackingCoverage.EXACT:
            self._proof_applicable = False
            checks.append(CheckResult("plan.tracking", CheckStatus.ERROR, frontier.issue))
        feedback = DecisionFeedback(True, tuple(checks), frontier)
        self._decisions[binding.id] = digest, feedback
        return feedback

    @_serialized
    def after_call(self, ticket: CallTicket, outcome: ToolOutcome) -> CallFeedback:
        if not isinstance(ticket, CallTicket) or not isinstance(outcome, ToolOutcome):
            raise TypeError("Expected a CallTicket and ToolOutcome")
        event = CallEvent(ticket.index, ticket.request, outcome)
        digest = fingerprint(event_data(event))
        previous = self._completed.get(ticket.id)
        if previous is not None:
            if previous[0] != ticket or previous[1] != digest:
                raise SessionError("Conflicting duplicate callback")
            return previous[2]
        if self._pending is None or ticket != self._pending[0] or ticket.session_id != self._id:
            raise SessionError("Unknown or mismatched call ticket")
        _, prepared = self._pending
        self._history.append(event)
        self._policy_checker.append(event)
        self._journal.append(
            freeze({"kind": "outcome", "ticket": ticket.id, "event": event_data(event)})
        )
        self._view_revision += 1
        if outcome.status != OutcomeStatus.SUCCESS or not prepared.matches.candidates:
            self._proof_applicable = False
        tool = self._tools[ticket.request.tool]
        checks: list[CheckResult] = []
        breaches: list[CheckResult] = []
        try:
            checks.extend(check_outcome(tool, ticket.request.arguments, outcome))
            checks.extend(self._policy_checker.check_current(CheckPhase.AFTER_CALL))
            breaches.extend(check for check in checks if check.blocks)
            self._tracker.commit(prepared, event)
            if self._tracker.state.coverage != TrackingCoverage.EXACT:
                checks.append(
                    CheckResult("plan.tracking", CheckStatus.ERROR, self._tracker.state.issue)
                )
        except Exception as exc:
            failure = CheckResult(
                "session.processing", CheckStatus.ERROR, f"{type(exc).__name__}: {exc}"
            )
            checks.append(failure)
            breaches.append(failure)
        finally:
            self._pending = None
        self._breaches.extend(breaches)
        if breaches or self._tracker.state.coverage != TrackingCoverage.EXACT:
            self._proof_applicable = False
        if outcome.status == OutcomeStatus.UNCERTAIN and tool.effects.writes:
            uncertainty = CheckResult(
                f"{ticket.request.id}.effects",
                CheckStatus.UNCHECKABLE,
                "Effects are uncertain; further writes and completion require reconciliation",
            )
            self._uncertain.append(uncertainty)
            checks.append(uncertainty)
        feedback = CallFeedback(event, tuple(checks), self._tracker.state)
        self._completed[ticket.id] = ticket, digest, feedback
        return feedback

    @_serialized
    def reconcile_history(self, claims) -> ReconciliationFeedback:
        """Resolve missing past bindings without rewriting calls, policies, or breaches."""
        claims = tuple(claims)
        if not claims or any(not isinstance(claim, HistoricalBinding) for claim in claims):
            raise TypeError("Reconciliation requires explicit HistoricalBindings")
        if len({claim.id for claim in claims}) != len(claims):
            raise ValueError("Historical binding IDs must be unique")
        checked, records = [], []
        try:
            if self._pending is not None or self._tracker is None:
                raise EvidenceError(
                    "Reconciliation requires an installed plan with no pending call"
                )
            if self._tracker.state.coverage != TrackingCoverage.EXACT:
                raise EvidenceError("Reconciliation requires exact tracking coverage")
            if self._historical_checker is None:
                raise EvidenceError("No host historical-evidence checker is configured")
            if checker_identity(self._historical_checker) != self._historical_checker_identity:
                raise EvidenceError("Historical checker identity changed during the session")
            for claim in claims:
                digest = fingerprint(historical_data(claim))
                if claim.id in self._historical_ids:
                    if self._historical_ids[claim.id] != digest:
                        raise EvidenceError("Conflicting duplicate historical binding")
                    continue
                target = historical_target(self._tracker, claim)
                resolved = resolve_evidence(
                    claim.derivation, self._tools, self.history, fresh=False
                )
                validity = self._historical_checker.validate(
                    claim,
                    target,
                    resolved,
                    snapshot=self.snapshot,
                    history=self.history,
                )
                if not isinstance(validity, HistoricalValidity):
                    raise EvidenceError(
                        "Checker did not establish the fact at the original call time"
                    )
                checked.append(CheckedBinding(claim, resolved.value, validity.reads))
                records.append(
                    freeze(
                        {
                            "claim": historical_data(claim),
                            "value": resolved.value,
                            "reads": validity.reads,
                            "after_call_index": target.after_call_index,
                            "plan_revision": self._plan_revision,
                        }
                    )
                )
            if not checked:
                return ReconciliationFeedback(True, (), self.frontier)
            replacement = replay_progress(self._tracker, self._tracker._historical + tuple(checked))
        except Exception as exc:
            return ReconciliationFeedback(
                False,
                (
                    CheckResult(
                        "history.reconciliation",
                        CheckStatus.UNCHECKABLE,
                        f"{type(exc).__name__}: {exc}",
                    ),
                ),
                self.frontier,
            )
        self._tracker = replacement
        self._historical_bindings.extend(records)
        for binding in checked:
            self._historical_ids[binding.claim.id] = fingerprint(historical_data(binding.claim))
        self._journal.append(
            freeze(
                {
                    "kind": "reconcile",
                    "claims": tuple(historical_data(binding.claim) for binding in checked),
                }
            )
        )
        self._proof_applicable = False  # Past eligibility was outside the admitted proof premises.
        self._view_revision += 1
        return ReconciliationFeedback(True, (), self.frontier)

    @_serialized
    def before_finish(self) -> Completion:
        checks = list(self._breaches) + list(self._uncertain)
        if self._pending is not None:
            checks.append(
                CheckResult("session.pending", CheckStatus.PENDING, "A tool outcome is pending")
            )
        checks.extend(self._policy_checker.check_current(CheckPhase.FINISH))
        policies_satisfied = not any(check.blocks for check in checks)
        candidates = None if self._tracker is None else self._tracker.completion()
        witness = (
            candidates.witnesses[0] if candidates is not None and candidates.witnesses else None
        )
        halted_at = () if candidates is None else candidates.halted
        halt_reasons = ()
        if halted_at and self._compiled is not None:
            found = (
                halt_reason(self._tracker.machine, self._compiled, configuration)
                for configuration in candidates.halted_configurations
            )
            halt_reasons = tuple(dict.fromkeys(reason for reason in found if reason is not None))
        if witness is None:
            detail = (
                "; ".join(candidates.issues) if candidates is not None else "No plan is installed"
            )
            if halted_at:
                detail = "The plan halted at " + ", ".join(halted_at) + "; it cannot proceed safely"
                for reason in halt_reasons:
                    detail += ". " + halt_sentence(reason)
            checks.append(
                CheckResult(
                    "plan.acceptance",
                    CheckStatus.PENDING,
                    detail or "No accepting execution is established",
                )
            )
        return Completion(
            witness is not None,
            policies_satisfied,
            tuple(checks),
            witness,
            () if candidates is None else candidates.issues,
            halted_at,
            halt_reasons,
        )
