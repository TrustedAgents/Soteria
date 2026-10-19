"""Explicit computed bindings, distinct from actual external tool events."""

from dataclasses import dataclass

from soteria.language.decoding import record
from soteria.language.names import require_id, require_name
from soteria.language.values import FrozenMap, Value, freeze, freeze_evidence
from soteria.runtime.events import CallEvent, event_data


@dataclass(frozen=True, slots=True)
class DecisionBinding:
    id: str
    decision: str
    arguments: FrozenMap
    result: Value

    def __post_init__(self):
        require_name(self.id)
        require_id(self.decision)
        arguments = freeze_evidence(self.arguments)
        if not isinstance(arguments, FrozenMap):
            raise TypeError("Decision arguments must form a record")
        object.__setattr__(self, "arguments", arguments)
        object.__setattr__(self, "result", freeze_evidence(self.result))


def decision_binding_data(binding):
    return freeze(
        {
            "id": binding.id,
            "decision": binding.decision,
            "arguments": binding.arguments,
            "result": binding.result,
        }
    )


def decision_binding_from_data(value):
    record(value, "id decision arguments result", "decision binding")
    return DecisionBinding(value["id"], value["decision"], value["arguments"], value["result"])


def progress_data(event: CallEvent | DecisionBinding):
    return (
        freeze({"kind": "call", "event": event_data(event)})
        if isinstance(event, CallEvent)
        else freeze({"kind": "decision", "binding": decision_binding_data(event)})
    )
