"""Canonical plan identity independent of provider objects and solver state."""

from soteria.language.encoding import LANGUAGE_VERSION, expression_data
from soteria.language.plans import Binding, Call, ForEach, PlanDefinition
from soteria.language.types import type_data
from soteria.language.values import Value, freeze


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
