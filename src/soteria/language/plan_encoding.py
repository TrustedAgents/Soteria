"""Canonical plan identity independent of provider objects and solver state."""

from soteria.language.decoding import record, sequence
from soteria.language.encoding import LANGUAGE_VERSION, expression_data, expression_from_data
from soteria.language.plans import (
    Binding,
    Call,
    ChoiceMode,
    ForEach,
    Invoke,
    PlanContract,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import type_data, type_from_data
from soteria.language.values import FrozenMap, Value, freeze


def _bindings(items: tuple[Binding, ...]) -> Value:
    return freeze(
        tuple({"name": item.name, "value": expression_data(item.value)} for item in items)
    )


def plan_data(plan: PlanDefinition) -> Value:
    states = []
    for state in plan.states:
        transitions = []
        for transition in state.transitions:
            action = transition.action
            transitions.append(
                {
                    "id": transition.id,
                    "target": transition.target,
                    "guard": expression_data(transition.guard),
                    "updates": _bindings(transition.updates),
                    "action": None
                    if action is None
                    else {
                        "kind": "call"
                        if isinstance(action, Call)
                        else "foreach"
                        if isinstance(action, ForEach)
                        else "invoke",
                        **(
                            {"tool": action.tool}
                            if isinstance(action, Call)
                            else {"plan": action.plan}
                        ),
                        "arguments": _bindings(action.arguments),
                        "bind": action.bind,
                        **(
                            {
                                "collection": expression_data(action.collection),
                                "item": action.item,
                                "index": action.index,
                                "max_items": action.max_items,
                            }
                            if isinstance(action, ForEach)
                            else {}
                        ),
                    },
                }
            )
        states.append(
            {
                "id": state.id,
                "mode": state.mode.value,
                "transitions": transitions,
                "terminal": state.terminal.value if state.terminal else None,
                "output": expression_data(state.output) if state.output is not None else None,
                "failure": state.failure,
            }
        )
    return freeze(
        {
            "language_version": LANGUAGE_VERSION,
            "id": plan.id,
            "version": plan.version,
            "entry": plan.entry,
            "parameters": type_data(plan.parameters),
            "variables": type_data(plan.variables),
            "result": type_data(plan.result),
            "requires": expression_data(plan.contract.requires),
            "ensures": expression_data(plan.contract.ensures),
            "states": sorted(states, key=lambda state: state["id"]),
        }
    )


def _bindings_from_data(value):
    result = []
    for binding in sequence(value, "Bindings"):
        record(binding, "name value", "binding")
        result.append(Binding(binding["name"], expression_from_data(binding["value"])))
    return tuple(result)


def _action_from_data(value):
    if value is None:
        return None
    if not isinstance(value, FrozenMap):
        raise ValueError("Action must be a record")
    kind = value.get("kind")
    if kind == "call":
        record(value, "kind tool arguments bind", "call")
        return Call(value["tool"], _bindings_from_data(value["arguments"]), value["bind"])
    if kind == "invoke":
        record(value, "kind plan arguments bind", "invocation")
        return Invoke(value["plan"], _bindings_from_data(value["arguments"]), value["bind"])
    if kind == "foreach":
        record(value, "kind plan arguments bind collection item index max_items", "iteration")
        return ForEach(
            value["plan"],
            expression_from_data(value["collection"]),
            _bindings_from_data(value["arguments"]),
            value["item"],
            value["index"],
            value["bind"],
            value["max_items"],
        )
    raise ValueError("Unknown action encoding")


def plan_from_data(value: Value) -> PlanDefinition:
    """Decode language objects; structural validation and proof admission are separate."""
    record(
        value,
        "language_version id version entry parameters variables result requires ensures states",
        "plan",
    )
    if value["language_version"] != LANGUAGE_VERSION:
        raise ValueError("Unsupported plan language version")
    states = []
    for state in sequence(value["states"], "States"):
        record(state, "id mode transitions terminal output failure", "state")
        transitions = []
        for edge in sequence(state["transitions"], "Transitions"):
            record(edge, "id target guard updates action", "transition")
            transitions.append(
                Transition(
                    edge["id"],
                    edge["target"],
                    expression_from_data(edge["guard"]),
                    _action_from_data(edge["action"]),
                    _bindings_from_data(edge["updates"]),
                )
            )
        states.append(
            State(
                state["id"],
                tuple(transitions),
                ChoiceMode(state["mode"]),
                None if state["terminal"] is None else Terminal(state["terminal"]),
                None if state["output"] is None else expression_from_data(state["output"]),
                state["failure"],
            )
        )
    return PlanDefinition(
        value["id"],
        value["entry"],
        tuple(states),
        type_from_data(value["parameters"]),
        type_from_data(value["variables"]),
        type_from_data(value["result"]),
        PlanContract(
            expression_from_data(value["requires"]), expression_from_data(value["ensures"])
        ),
        value["version"],
    )
