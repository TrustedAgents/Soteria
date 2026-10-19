"""One cumulative budget and one actual-history session per task attempt."""

from dataclasses import asdict, replace
from time import perf_counter_ns

from soteria.agent import Agent, StopReason
from soteria.agent.protocol import AgentLimits
from soteria.guidance.rendering import TokenBudget
from soteria.interfaces.configuration import configuration_data
from soteria.language.types import conforms
from soteria.language.values import fingerprint, freeze, thaw
from soteria.runtime.events import event_data
from soteria.telemetry import AttemptMetrics, ModelCallKind, summarize

from .audit import audit_cancellations
from .environment import AirlineEnvironment
from .plans import PROCESS, ROOT
from .policies import TASK
from .rendering import PromptRenderer
from .tools import FACTS

LIMITS = AgentLimits(
    turns=96,
    replans=0,
    retrievals=32,
    model_tokens=50000,
    guidance=TokenBudget(1536),
    retrieval=TokenBudget(2048),
    feedback=TokenBudget(512),
)


def remaining_limits(limits, phases):
    calls = tuple(call for phase in phases for call in phase.model_calls)
    if any(call.usage is None for call in calls):
        return None
    values = {
        "turns": limits.turns - len(calls),
        "retrievals": limits.retrievals - sum(phase.retrievals for phase in phases),
        "blocked_calls": limits.blocked_calls - sum(phase.blocks for phase in phases),
        "blocked_decisions": limits.blocked_decisions
        - sum(phase.rejected_decisions for phase in phases),
        "model_tokens": None
        if limits.model_tokens is None
        else limits.model_tokens - sum(call.usage.total for call in calls),
    }
    if any(values[key] <= 0 for key in ("turns", "blocked_calls", "blocked_decisions")):
        return None
    if values["model_tokens"] is not None and values["model_tokens"] <= 0:
        return None
    return replace(limits, **values)


def run_attempt(case, data_dir, layout, provider_factory, *, attempt_id, limits=LIMITS, dafny=None):
    if limits.replans != 0:
        raise ValueError(
            "This execution study uses host-supplied verified phases, with no model replanning"
        )
    environment = AirlineEnvironment.load(data_dir, confirm=lambda details: True)
    native_manifest = environment.implementation_manifest()
    engine = environment.engine(dafny=dafny)
    session = engine.start_session(TASK.id, case.context)
    renderer = PromptRenderer(session, layout)
    provider = provider_factory(renderer)
    phases, verification, messages = [], [], []
    reason, finished = "error", False

    def phase(plan, bindings):
        nonlocal reason
        allowance = remaining_limits(limits, phases)
        if allowance is None:
            reason = "limit_or_missing_usage"
            return False
        started = perf_counter_ns()
        artifact = session.verify(plan, bindings)
        verification.append(
            {
                "plan": plan.id,
                "bindings_fingerprint": fingerprint(freeze(bindings)),
                "bindings": thaw(freeze(bindings)),
                "history_length": len(session.history),
                "duration_ns": perf_counter_ns() - started,
                "proved": artifact.report.proved,
                "diagnostics": artifact.report.diagnostics,
                "backend": artifact.report.backend_version,
            }
        )
        if not artifact.report.proved:
            reason = "verification_failed"
            return False
        session.install_plan(artifact, bindings)
        renderer.phase(plan, bindings)
        result = Agent(engine, provider, limits=allowance).run(
            session, attempt_id=f"{attempt_id}:phase{len(phases)}"
        )
        phases.append(result.metrics)
        messages.append(result.message)
        reason = result.reason.value
        return result.reason == StopReason.COMPLETE

    try:
        if phase(ROOT, case.context):
            bookings = session.before_finish().witness.output
            if (
                type(bookings) is not tuple
                or len(bookings) > 7
                or not all(conforms(item, FACTS) for item in bookings)
            ):
                raise ValueError("Collection phase did not return its declared booking facts")
            finished = True
            for booking in bookings:
                if not phase(PROCESS, case.context | {"current": booking, "bookings": bookings}):
                    finished = False
                    break
    except Exception as exc:
        reason, finished = "error", False
        messages.append(f"{type(exc).__name__}: {exc}")
    try:
        grading = environment.evaluate(case)
    except Exception as exc:
        grading = {
            "database_matches": False,
            "required_inspections_present": False,
            "actual_cancellations": tuple(environment.cancelled),
            "expected_cancellations": case.expected_cancellations,
            "error": f"{type(exc).__name__}: {exc}",
        }
    try:
        audit = audit_cancellations(session.history, environment.initial, case.user_id)
    except Exception as exc:
        audit = {"conformant": False, "issues": (f"Audit failed: {type(exc).__name__}: {exc}",)}
    actual, expected = grading["actual_cancellations"], grading["expected_cancellations"]
    task_succeeded = (
        finished
        and grading["database_matches"]
        and grading["required_inspections_present"]
        and sorted(actual) == sorted(expected)
    )
    if finished and not task_succeeded:
        reason = "task_mismatch"
    conformant = (
        audit["conformant"]
        and not session.breaches
        and not session.unresolved_effects
        and session.before_finish().policies_satisfied
        and all(phase.conformant for phase in phases)
    )
    calls = tuple(call for phase in phases for call in phase.model_calls)
    metrics = AttemptMetrics(
        id=attempt_id,
        completed=task_succeeded,
        conformant=conformant,
        model_calls=calls,
        tool_calls=len(session.history),
        blocks=sum(phase.blocks for phase in phases),
        violations=sum(phase.violations for phase in phases),
        retrievals=sum(phase.retrievals for phase in phases),
        peak_frontier=max((phase.peak_frontier for phase in phases), default=0),
        incomplete_coverage_events=sum(phase.incomplete_coverage_events for phase in phases),
        rejected_decisions=sum(phase.rejected_decisions for phase in phases),
    )
    return metrics, {
        "id": attempt_id,
        "case": case.id,
        "layout": layout,
        "reason": reason,
        "phase_sequence_completed": finished,
        "metrics": asdict(metrics),
        "grading": grading,
        "independent_audit": audit,
        "messages": messages,
        "verification": verification,
        "model_responses": getattr(provider, "responses", ()),
        "model_exchanges": getattr(provider, "exchanges", ()),
        "task_context": case.context,
        "configuration": thaw(configuration_data(session.snapshot)),
        "configuration_fingerprint": session.snapshot.fingerprint,
        "native_implementation_sha256": native_manifest,
        "planning_calls": sum(call.kind == ModelCallKind.PLANNING for call in calls),
        "repair_calls": sum(call.kind == ModelCallKind.REPAIR for call in calls),
        "actual_history": [thaw(event_data(event)) for event in session.history],
        "decisions": [thaw(binding) for binding in session.decision_bindings],
    }


def totals(attempts):
    result = {}
    for layout in ("compact", "full_context"):
        summary = summarize(tuple(metrics for selected, metrics in attempts if selected == layout))
        result[layout] = {
            **asdict(summary),
            "success_rate": summary.success_rate,
            "tokens_per_conformant_completion": summary.tokens_per_conformant_completion,
        }
    return result
