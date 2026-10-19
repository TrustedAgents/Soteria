"""Rebuild sessions through their public lifecycle without dispatching tools."""

from soteria.interfaces.configuration import ConfigurationSnapshot
from soteria.language.decoding import record
from soteria.language.names import require_name
from soteria.language.plan_encoding import plan_from_data
from soteria.language.values import value_equal
from soteria.runtime.checkpoints import SessionCheckpoint, session_state_data
from soteria.runtime.decisions import decision_binding_from_data
from soteria.runtime.events import event_from_data, request_from_data
from soteria.runtime.historical import checker_identity, historical_from_data
from soteria.runtime.session import CallTicket, Session, SessionError
from soteria.verification.service import VerificationService


def replay_session(
    configuration: ConfigurationSnapshot,
    checkpoint: SessionCheckpoint,
    *,
    task_type: str,
    frontier_limit: int = 1024,
    verification: VerificationService | None = None,
    historical_checker=None,
) -> Session:
    """Restore host-trusted history; this does not authenticate external storage.

    The host must transfer exclusive session ownership before resuming. This
    function supplies no distributed lease and never retries pending dispatch.
    A saved verified admission is reverified against its original history prefix.
    """
    if not isinstance(checkpoint, SessionCheckpoint):
        raise TypeError("Replay requires a SessionCheckpoint")
    data = checkpoint.data
    if data["configuration"] != configuration.fingerprint or data["task_type"] != task_type:
        raise SessionError("Checkpoint configuration or task type differs from the host request")
    if type(frontier_limit) is not int or frontier_limit != data["frontier_limit"]:
        raise SessionError("Replay requires the original frontier resource limit")
    if checker_identity(historical_checker) != data["historical_checker"]:
        raise SessionError("Replay requires the original historical checker identity")
    session = Session(
        configuration,
        task_type,
        data["context"],
        frontier_limit=frontier_limit,
        verification=verification,
        historical_checker=historical_checker,
    )
    # Keep callback identities; the newly created guidance renderer intentionally
    # retains its fresh namespace so old action cursors cannot be reused.
    session._id = data["session"]
    tickets = set()
    for entry in data["journal"]:
        kind = entry.get("kind") if hasattr(entry, "get") else None
        if kind == "install":
            record(entry, "kind plan bindings verified", "plan admission")
            if type(entry["verified"]) is not bool:
                raise SessionError("Admission proof status must be boolean")
            plan = plan_from_data(entry["plan"])
            if entry["verified"]:
                artifact = session.verify(plan, entry["bindings"])
                session.install_plan(artifact, entry["bindings"])
            else:
                session.install_unverified_plan(plan, entry["bindings"])
        elif kind == "authorize":
            record(entry, "kind ticket", "authorization")
            saved = record(entry["ticket"], "id session request index plan_revision", "call ticket")
            require_name(saved["id"])
            if saved["id"] in tickets or saved["session"] != session._id:
                raise SessionError("Duplicate or foreign ticket in checkpoint")
            if type(saved["index"]) is not int or type(saved["plan_revision"]) is not int:
                raise SessionError("Ticket indices and revisions must be integers")
            request = request_from_data(saved["request"])
            authorization = session.before_call(request)
            if not authorization.allowed:
                raise SessionError("Recorded authorization is no longer allowed")
            generated = authorization.ticket
            if (
                saved["index"] != generated.index
                or saved["plan_revision"] != generated.plan_revision
            ):
                raise SessionError("Ticket does not match the replayed history and plan")
            ticket = CallTicket(
                saved["id"], saved["session"], request, saved["index"], saved["plan_revision"]
            )
            session._pending = ticket, session._pending[1]
            session._journal[-1] = entry
            tickets.add(ticket.id)
        elif kind == "decision":
            record(entry, "kind binding", "decision event")
            if not session.record_decision(decision_binding_from_data(entry["binding"])).accepted:
                raise SessionError("Recorded decision is no longer valid")
        elif kind == "reconcile":
            record(entry, "kind claims", "historical reconciliation")
            if not session.reconcile_history(
                tuple(historical_from_data(claim) for claim in entry["claims"])
            ).accepted:
                raise SessionError("Historical evidence is no longer valid")
        elif kind == "outcome":
            record(entry, "kind ticket event", "outcome")
            event = event_from_data(entry["event"])
            pending = session._pending
            if (
                pending is None
                or entry["ticket"] != pending[0].id
                or event.index != pending[0].index
                or event.request != pending[0].request
            ):
                raise SessionError("Outcome does not match its pending authorization")
            session.after_call(pending[0], event.outcome)
        else:
            raise SessionError("Unknown checkpoint journal entry")
    if not value_equal(tuple(session._journal), data["journal"]) or not value_equal(
        session_state_data(session), data["state"]
    ):
        raise SessionError("Replayed state differs from the saved session state")
    return session
