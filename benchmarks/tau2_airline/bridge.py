"""External execution adapter: verify segments, authorize once, correlate outcomes."""

from dataclasses import asdict
from uuid import uuid4

from soteria import Soteria
from soteria.authoring import parse_plan
from soteria.language.values import thaw
from soteria.runtime.events import OutcomeStatus, ToolOutcome, event_data, request_data
from soteria.verification.dafny.runner import DafnyRunner

from .catalog import TOOL_MAP, WRITES, AirlineCatalog
from .normalization import result
from .plans import AirlinePlans
from .policies import TASK, AirlinePolicies


def make_engine(timeout=60):
    return Soteria(
        tools=(AirlineCatalog(),),
        plans=(AirlinePlans(),),
        policies=(AirlinePolicies(),),
        task_types=(TASK,),
        dafny=DafnyRunner(timeout_seconds=timeout),
    )


def blocking(checks):
    return [dict(id=c.id, status=c.status.value, message=c.message) for c in checks if c.blocks]


class Bridge:
    def __init__(self, engine, save):
        self.session = engine.start_session(TASK.id, {})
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
                plan_id=f"airline.segment{self.plans}",
                tools=TOOL_MAP,
                plans={p.id: p for p in AirlinePlans.plans},
            ).plan
            if sum(t.action is not None for s in plan.states for t in s.transitions) > 8:
                raise ValueError("A segment may contain at most eight action sites")
        else:
            plan = next(p for p in AirlinePlans.plans if p.id == plan_id)
        artifact = self.session.verify(plan, bindings or {})
        report = artifact.report
        self.save(
            "verification",
            dict(
                number=self.plans,
                proved=report.proved,
                diagnostics=report.diagnostics,
                elapsed_seconds=report.elapsed_seconds,
                backend_version=report.backend_version,
                source=report.program.source,
                premises=thaw(report.program.premises),
                source_map=thaw(report.program.source_map),
                results=[asdict(r) for r in report.results],
            ),
        )
        if report.proved:
            self.session.install_plan(artifact, bindings or {})
            self.checkpoint()
        return dict(
            proved=report.proved,
            diagnostics=report.diagnostics[-6000:],
            unsupported=[r.message for r in report.results if r.obligation.unsupported],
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
            ),
        )
        if not authorization.allowed:
            raise ValueError(f"Call blocked: {blocking(authorization.checks)}")
        self.pending = authorization.ticket
        self.checkpoint()  # Persist the execution ticket before native dispatch.
        return request

    def observe(self, call_id, native, *, error=False):
        if self.pending is None or self.pending.request.id != call_id:
            raise ValueError("Native response does not match the outstanding execution ticket")
        ticket = self.pending
        name = ticket.request.tool.removeprefix("airline.")
        self.save("native_result", dict(id=call_id, name=name, error=error, value=native))
        if error:
            # Native airline writes can mutate part of the DB before throwing.
            status = OutcomeStatus.UNCERTAIN if name in WRITES else OutcomeStatus.FAILED
            outcome = ToolOutcome(status, message=str(native))
        else:
            try:
                outcome = ToolOutcome(
                    OutcomeStatus.SUCCESS, result(name, ticket.request.arguments, native)
                )
            except Exception as exc:
                outcome = ToolOutcome(OutcomeStatus.INVALID, message=f"Projection failed: {exc}")
        feedback = self.session.after_call(ticket, outcome)
        self.pending = None
        self.save("event", thaw(event_data(feedback.event)))
        self.checkpoint()
        if self.session.breaches or self.session.unresolved_effects:
            raise ValueError(f"Execution stopped: {blocking(feedback.checks)}")
        return feedback.event
