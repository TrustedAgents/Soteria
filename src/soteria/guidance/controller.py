"""Session-owned views and references; callers serialize access with the session."""

from soteria.guidance.machine import TrackingError
from soteria.guidance.options import ActionIndex, next_options
from soteria.guidance.rendering import GuidanceRenderer
from soteria.guidance.residual import residual_graph
from soteria.guidance.tracker import TrackingCoverage
from soteria.language.types import type_data
from soteria.language.values import freeze, value_equal
from soteria.runtime.decisions import DecisionBinding
from soteria.runtime.events import CallRequest
from soteria.runtime.evidence import EvidenceError


class GuidanceController:
    def __init__(self, namespace: str):
        self.renderer = GuidanceRenderer(namespace)
        self.index = ActionIndex()
        self.full = None

    def build(
        self,
        tracker,
        revision,
        pending,
        proof_applicable,
        completion,
        recent_event,
        *,
        resolve_recipe=None,
        compiled=None,
        task_description="",
        postcondition=None,
        completion_obligations=(),
    ):
        actions, unresolved = (), []
        coverage = "unavailable" if tracker is None else tracker.state.coverage.value
        issue = "No plan is installed" if tracker is None else tracker.state.issue
        if tracker is not None:
            for item in tracker.state.deferred:
                unresolved.append(
                    {
                        "state": item.configuration.state,
                        "events": len(item.events),
                        "message": "Historical alignment is unresolved",
                    }
                )
            if not pending and tracker.state.coverage == TrackingCoverage.EXACT:
                try:
                    options = next_options(tracker.machine, tracker.state.configurations)
                    eligible = []
                    for action in options.actions:
                        try:
                            if resolve_recipe is not None and action.derivation is not None:
                                resolved = resolve_recipe(action.derivation)
                                if not value_equal(resolved.value, action.arguments):
                                    raise EvidenceError(
                                        "Derivation does not match proposed arguments"
                                    )
                        except EvidenceError as exc:
                            unresolved.extend(
                                {
                                    "state": state,
                                    "transition": transition,
                                    "missing": (),
                                    "message": f"Action requires refreshed evidence: {exc}",
                                }
                                for state, transition in action.routes
                            )
                        else:
                            eligible.append(action)
                    actions = tuple(eligible)
                    unresolved.extend(
                        {
                            "state": item.state,
                            "transition": item.transition,
                            "missing": item.missing,
                            "message": item.message,
                        }
                        for item in options.unresolved
                    )
                except TrackingError as exc:
                    coverage, issue = "error", str(exc)
        indexed = self.index.update(actions)
        residual = residual_graph(tracker, compiled)
        self.full = freeze(
            {
                "state": str(revision),
                "coverage": coverage,
                "issue": issue,
                "pending": pending,
                "finish_allowed": completion.allowed,
                "halted": completion.halted,
                "halt_reasons": completion.halt_reasons,
                "proof_applicable": proof_applicable,
                "actions": tuple(
                    {
                        "id": action.id,
                        **(
                            {"tool": action.option.tool}
                            if action.option.decision is None
                            else {
                                "decision": action.option.decision.id,
                                "description": action.option.decision.description,
                                "result_type": type_data(action.option.decision.result),
                                "specification_ref": f"decision:{action.option.decision.id}",
                            }
                        ),
                        "arguments": action.option.arguments,
                        "alternatives": action.option.alternatives,
                    }
                    for action in indexed
                ),
                "unresolved": unresolved,
                "checks": tuple(
                    {"id": check.id, "status": check.status.value, "message": check.message}
                    for check in completion.checks
                    if check.blocks
                ),
                "recent_event": recent_event,
                "path_issues": completion.path_issues,
                "residual": residual,
                "remaining": {
                    "task": task_description,
                    "plan_postcondition": postcondition,
                    "acceptance_required": not completion.plan_accepted,
                    "halted_at": completion.halted_at,
                    "completion_obligations": completion_obligations,
                    "outstanding_checks": tuple(
                        check.id for check in completion.checks if check.blocks
                    ),
                },
                "needs_expansion": False,
            }
        )
        return self.full

    def require_current(self, cursor):
        if self.full is None or self.renderer.state_for(cursor) != self.full["state"]:
            raise TrackingError(
                "stale_guidance", "Retrieve current guidance before resolving this reference"
            )

    def request(self, identifier, call_id, cursor):
        self.require_current(cursor)
        option = self.index.get(identifier)
        if option.decision is not None:
            raise TrackingError("action_kind", "This action requires a decision binding")
        return CallRequest(call_id, option.tool, option.arguments, derivation=option.derivation)

    def decision_binding(self, identifier, binding_id, result, cursor):
        self.require_current(cursor)
        option = self.index.get(identifier)
        if option.decision is None:
            raise TrackingError("action_kind", "This action requires a tool call")
        return DecisionBinding(binding_id, option.decision.id, option.arguments, result)

    def resolve(self, reference, cursor):
        self.require_current(cursor)
        if reference == "snapshot":
            return self.full
        if reference in ("actions", "residual", "remaining"):
            return self.full[reference]
        return self.index.get(reference).arguments
