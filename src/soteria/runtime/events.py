"""Immutable identities and outcomes for the mediated tool-call lifecycle."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from soteria.language.decoding import record
from soteria.language.names import require_id, require_name
from soteria.language.values import FrozenMap, UnsupportedValue, Value, freeze, freeze_evidence
from soteria.runtime.provenance import EvidenceExpression, evidence_data, evidence_from_data


class Alignment(str, Enum):
    AUTO = "auto"
    OFF_PLAN = "off_plan"


class OutcomeStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    UNCERTAIN = "uncertain"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class CallRequest:
    id: str
    tool: str
    arguments: FrozenMap
    alignment: Alignment = Alignment.AUTO
    derivation: EvidenceExpression | None = None

    def __post_init__(self) -> None:
        require_name(self.id)
        require_id(self.tool)
        if not isinstance(self.alignment, Alignment):
            raise TypeError("Unknown alignment intent")
        if self.derivation is not None and not isinstance(self.derivation, EvidenceExpression):
            raise TypeError("Call derivation must be an EvidenceExpression")
        if self.derivation is not None:
            freeze_evidence(evidence_data(self.derivation))
        arguments = freeze_evidence(self.arguments)
        if not isinstance(arguments, FrozenMap):
            raise TypeError("Tool arguments must form a record")
        object.__setattr__(self, "arguments", arguments)


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    status: OutcomeStatus
    result: Value = None
    message: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.status, OutcomeStatus):
            raise TypeError("Unknown outcome status")
        if type(self.message) is not str:
            raise TypeError("Outcome message must be a string")
        try:
            value = freeze_evidence(self.result)
        except (UnsupportedValue, RecursionError) as exc:
            # Preserve a reportable outcome when an external result cannot be modeled.
            # In particular, do not lose the pending call by throwing during callback construction.
            value = None
            object.__setattr__(self, "status", OutcomeStatus.INVALID)
            object.__setattr__(self, "message", f"Unsupported tool result: {exc}")
        object.__setattr__(self, "result", value)


@dataclass(frozen=True, slots=True)
class CallEvent:
    index: int
    request: CallRequest
    outcome: ToolOutcome

    def __post_init__(self) -> None:
        if type(self.index) is not int or self.index < 1:
            raise ValueError("Event index must be a positive integer")
        if not isinstance(self.request, CallRequest) or not isinstance(self.outcome, ToolOutcome):
            raise TypeError("Events require a typed request and outcome")


def request_data(request: CallRequest) -> Value:
    return freeze(
        {
            "id": request.id,
            "tool": request.tool,
            "arguments": request.arguments,
            "alignment": request.alignment.value,
            "derivation": None if request.derivation is None else evidence_data(request.derivation),
        }
    )


def event_data(event: CallEvent) -> Value:
    return freeze(
        {
            "index": event.index,
            "request": request_data(event.request),
            "outcome": {
                "status": event.outcome.status.value,
                "result": event.outcome.result,
                "message": event.outcome.message,
            },
        }
    )


def request_from_data(value: Value) -> CallRequest:
    record(value, "id tool arguments alignment derivation", "call request")
    return CallRequest(
        value["id"],
        value["tool"],
        value["arguments"],
        Alignment(value["alignment"]),
        None if value["derivation"] is None else evidence_from_data(value["derivation"]),
    )


def event_from_data(value: Value) -> CallEvent:
    record(value, "index request outcome", "call event")
    outcome = record(value["outcome"], "status result message", "outcome")
    return CallEvent(
        value["index"],
        request_from_data(value["request"]),
        ToolOutcome(OutcomeStatus(outcome["status"]), outcome["result"], outcome["message"]),
    )
