"""External execution adapter: verify segments, authorize once, correlate outcomes."""

import time
from dataclasses import asdict
from functools import lru_cache
from uuid import uuid4

from benchmarks.tau2_domains import domain
from soteria import Soteria
from soteria.authoring import parse_plan
from soteria.language.values import thaw
from soteria.runtime.events import OutcomeStatus, ToolOutcome, event_data, request_data
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import failure_diagnostics

from .recording import RecordingVerifier, proof_record


def make_engine(timeout=60, proof_directory=None, domain_name="airline"):
    spec = domain(domain_name)
    runner = DafnyRunner(timeout_seconds=timeout)
    return Soteria(
        tools=(spec.catalog(),),
        plans=(spec.plans(),),
        policies=(spec.policies(),),
        task_types=(spec.task,),
        dafny=runner if proof_directory is None else RecordingVerifier(runner, proof_directory),
        modular_verification=True,
        trace_contracts=True,
    )


@lru_cache(maxsize=None)
def shared_engine(timeout=60, proof_directory=None, domain_name="airline"):
    """One engine for every task of a run, so a certificate is proved once per run."""
    return make_engine(timeout, proof_directory, domain_name)


def authored(failure, proposed, domain_name="airline"):
    """A failure as its planner can use it: no position in a plan it did not write."""
    inside = failure.get("plan")
    if inside in (None, proposed) and proposed.startswith(f"{domain_name}.segment"):
        return failure
    hidden = ("source_line", "source_state", "state", "boundary")
    return {key: value for key, value in failure.items() if key not in hidden} | {
        "in_reusable_plan": inside or proposed
    }


class CallBlocked(ValueError):
    """The runtime monitor refused a call; nothing was sent to the tool."""

    def __init__(self, request, checks):
        super().__init__(f"Call blocked: {checks}")
        self.request, self.checks = request, checks


def blocking(checks):
    return [dict(id=c.id, status=c.status.value, message=c.message) for c in checks if c.blocks]


class Bridge:
    def __init__(self, engine, save, domain_name="airline"):
        self.domain = domain(domain_name)
        self.session = engine.start_session(self.domain.task.id, {})
        self.save = save
        self.pending = None
        self.plans = 0
        self.cursor = None

    def checkpoint(self):
        self.save("checkpoint", thaw(self.session.checkpoint().data))

    def propose(self, *, source=None, plan_id=None, bindings=None):
        if self.pending:
            raise ValueError("Cannot replace a plan with a native call pending")
        if self.session.breaches or self.session.unresolved_effects:
            raise ValueError("Actual violations or uncertain effects require host reconciliation")
        self.plans += 1
        if (source is None) == (plan_id is None):
            raise ValueError("Provide exactly one of source or plan_id")
        self.save(
            "proposal",
            dict(number=self.plans, source=source, plan_id=plan_id, bindings=bindings or {}),
        )
        if source is not None:
            if type(source) is not str or len(source) > 16000:
                raise ValueError("Plan source must be at most 16000 characters")
            plan = parse_plan(
                source,
                plan_id=f"{self.domain.name}.segment{self.plans}",
                tools=self.domain.tools,
                plans={p.id: p for p in self.domain.plans.plans},
            ).plan
            sites = sum(t.action is not None for s in plan.states for t in s.transitions)
            if sites > 8:
                raise ValueError(
                    f"A segment may contain at most eight action sites; this one has {sites}. "
                    "Propose the first steps now and the rest in a later segment"
                )
        else:
            plan = next((p for p in self.domain.plans.plans if p.id == plan_id), None)
            if plan is None:
                if plan_id in self.domain.tools:
                    raise ValueError(
                        f"{plan_id} is a tool, not a reusable plan: call it in a plan_source "
                        f'segment with tool("{plan_id}", ...)'
                    )
                raise ValueError(f"Unknown reusable plan {plan_id!r}; use a plan_id listed above")
        started = time.monotonic()
        artifact = self.session.verify(plan, bindings or {})
        wall = time.monotonic() - started  # With generation and any certification.
        report = artifact.report
        failures = [
            authored(failure, plan.id, self.domain.name)
            for failure in thaw(
                failure_diagnostics(
                    report,
                    self.domain.policies.policies,
                    tools=self.domain.tools,
                    # With the proposed plan itself, so a failed call is located in it.
                    plans={item.id: item for item in self.domain.plans.plans} | {plan.id: plan},
                    history=self.session.history,
                )
            )
        ]
        self.save(
            "verification",
            dict(
                number=self.plans,
                **proof_record(report),
                failures=failures,
                wall_seconds=round(wall, 3),
            ),
        )
        if report.proved:
            self.session.install_plan(artifact, bindings or {})
            self.checkpoint()
        unsupported = [r.message for r in report.results if r.obligation.unsupported]
        # Name the unproved rule and its plan line. Raw verifier output is sent
        # only when nothing could be attributed, such as a timeout.
        return dict(
            proved=report.proved,
            failures=failures[:8],
            failure_count=len(failures),
            unsupported=unsupported,
            diagnostics=""
            if report.proved or failures or unsupported
            else report.diagnostics[-2000:],
        )

    def view(self):
        # Full view is local. Only a compact projection is sent to the model.
        guidance = self.session.guidance(100000)
        self.cursor = guidance.cursor
        data = self.session.retrieve("snapshot", 100000, cursor=self.cursor).data
        if "value" not in data:
            raise ValueError("Guidance exceeds the host's explicit retrieval limit")
        return thaw(data["value"])

    def dispatch(self, action_id):
        if self.pending:
            raise ValueError("A native call is already pending")
        if self.cursor is None:
            self.view()
        request = self.session.action_request(action_id, uuid4().hex, self.cursor)
        authorization = self.session.before_call(request)
        self.save(
            "authorization",
            dict(
                request=thaw(request_data(request)),
                allowed=authorization.allowed,
                checks=blocking(authorization.checks),
                all_checks=[asdict(check) for check in authorization.checks],
            ),
        )
        if not authorization.allowed:
            raise CallBlocked(thaw(request_data(request)), blocking(authorization.checks))
        self.pending = authorization.ticket
        self.checkpoint()  # Persist the execution ticket before native dispatch.
        return request

    def observe(self, call_id, native, *, error=False):
        if self.pending is None or self.pending.request.id != call_id:
            raise ValueError("Native response does not match the outstanding execution ticket")
        ticket = self.pending
        name = ticket.request.tool.removeprefix(self.domain.name + ".")
        self.save("native_result", dict(id=call_id, name=name, error=error, value=native))
        if error:
            # Native airline writes can mutate part of the DB before throwing. Only
            # audited rejections, raised before any change, are plain failures.
            outcome = ToolOutcome(
                self.domain.normalization.error_status(name, native), message=str(native)
            )
        else:
            try:
                outcome = ToolOutcome(
                    OutcomeStatus.SUCCESS,
                    self.domain.project(name, ticket.request.arguments, native),
                )
            except Exception as exc:
                outcome = ToolOutcome(OutcomeStatus.INVALID, message=f"Projection failed: {exc}")
        feedback = self.session.after_call(ticket, outcome)
        self.pending = None
        self.save("event", thaw(event_data(feedback.event)))
        self.save(
            "after_call_checks", dict(id=call_id, checks=[asdict(c) for c in feedback.checks])
        )
        self.checkpoint()
        if self.session.breaches or self.session.unresolved_effects:
            raise ValueError(f"Execution stopped: {blocking(feedback.checks)}")
        return feedback.event
