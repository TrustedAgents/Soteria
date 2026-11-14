"""Immutable session checkpoints; host-owned history, never executable code."""

from dataclasses import dataclass

from soteria.language.compilation import COMPILER_VERSION
from soteria.language.decoding import record, sequence
from soteria.language.encoding import LANGUAGE_VERSION
from soteria.language.names import require_name
from soteria.language.values import FrozenMap, dumps, freeze, loads
from soteria.runtime.decisions import progress_data
from soteria.runtime.events import event_data, request_data

CHECKPOINT_FORMAT = "soteria.session.v5"


@dataclass(frozen=True, slots=True)
class SessionCheckpoint:
    data: FrozenMap

    def __post_init__(self):
        value = freeze(self.data)
        record(
            value,
            "format configuration language compiler session task_type context frontier_limit historical_checker journal state",
            "session checkpoint",
        )
        if (
            value["format"] != CHECKPOINT_FORMAT
            or value["language"] != LANGUAGE_VERSION
            or value["compiler"] != COMPILER_VERSION
        ):
            raise ValueError("Incompatible session checkpoint format or semantic version")
        require_name(value["session"])
        if type(value["frontier_limit"]) is not int or value["frontier_limit"] < 1:
            raise ValueError("Checkpoint frontier limit must be a positive integer")
        sequence(value["journal"], "Journal")
        object.__setattr__(self, "data", value)

    def to_json(self) -> str:
        return dumps(self.data)

    @classmethod
    def from_json(cls, source: str):
        return cls(loads(source))


def ticket_data(ticket):
    return freeze(
        {
            "id": ticket.id,
            "session": ticket.session_id,
            "request": request_data(ticket.request),
            "index": ticket.index,
            "plan_revision": ticket.plan_revision,
        }
    )


def _configuration_data(config):
    return {
        "state": config.state,
        "bindings": config.bindings,
        "observations": config.observations,
        "provenance": config.provenance,
        "path": tuple(
            {"transition": step.transition, "call": step.call_id, "decision": step.decision_id}
            for step in config.path
        ),
    }


def _check_data(check):
    return {
        "id": check.id,
        "status": check.status.value,
        "message": check.message,
        "required_now": check.required_now,
    }


def session_state_data(session):
    """Full semantic state for equality checking after replay; callers hold the lock."""
    frontier = session.frontier
    return freeze(
        {
            "plan_revision": session._plan_revision,
            "view_revision": session._view_revision,
            "history": tuple(event_data(event) for event in session.history),
            "decisions": session.decision_bindings,
            "historical": tuple(session._historical_bindings),
            "frontier": None
            if frontier is None
            else {
                "revision": frontier.revision,
                "configurations": tuple(
                    _configuration_data(config) for config in frontier.configurations
                ),
                "deferred": tuple(
                    {
                        "configuration": _configuration_data(item.configuration),
                        "events": tuple(progress_data(event) for event in item.events),
                    }
                    for item in frontier.deferred
                ),
                "coverage": frontier.coverage.value,
                "issue": frontier.issue,
            },
            "breaches": tuple(_check_data(check) for check in session.breaches),
            "uncertain": tuple(_check_data(check) for check in session.unresolved_effects),
            "pending": None if session._pending is None else ticket_data(session._pending[0]),
            "proof_applicable": session.proof_applicable,
        }
    )


def capture_checkpoint(session):
    return SessionCheckpoint(
        freeze(
            {
                "format": CHECKPOINT_FORMAT,
                "configuration": session.snapshot.fingerprint,
                "language": LANGUAGE_VERSION,
                "compiler": COMPILER_VERSION,
                "session": session._id,
                "task_type": session.task_type,
                "context": session.context,
                "frontier_limit": session._frontier_limit,
                "historical_checker": session._historical_checker_identity,
                "journal": tuple(session._journal),
                "state": session_state_data(session),
            }
        )
    )
