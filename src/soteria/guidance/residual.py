"""Shared future plan structure, separate from currently selectable actions."""

from soteria.language.encoding import expression_data
from soteria.language.plans import Call, evaluate_guards
from soteria.language.values import freeze
from soteria.runtime.historical import configuration_id


def residual_graph(tracker, compiled=None):
    """Describe live/deferred roots and share each structural continuation once.

    Future guards are conditions, not predictions. Only root evaluations use a
    concrete configuration, and unresolved historical roots never imply progress.
    No future edge is assigned an action ID or dispatch authority.
    """
    if tracker is None:
        return freeze({"roots": (), "nodes": {}, "scopes": ()})
    machine = tracker.machine
    roots = []
    pending = []
    for config, deferred in (
        *((config, None) for config in tracker.state.configurations),
        *((item.configuration, item) for item in tracker.state.deferred),
    ):
        state = machine.states[config.state]
        guards = evaluate_guards(state, config.bindings, machine.schema)
        roots.append(
            {
                "configuration": configuration_id(config),
                "state": config.state,
                "status": "live" if deferred is None else "unresolved_history",
                "pending_events": 0 if deferred is None else len(deferred.events),
                "transitions": tuple(
                    {
                        "transition": transition.id,
                        "status": "error"
                        if guard.error
                        else "enabled"
                        if guard.is_true
                        else "disabled"
                        if guard.known
                        else "unknown",
                        "missing": tuple(sorted(guard.missing)),
                    }
                    for transition, guard in zip(state.transitions, guards, strict=True)
                ),
            }
        )
        pending.append(config.state)
    origins = {} if compiled is None else {origin.state: origin for origin in compiled.origins}
    nodes = {}
    while pending:
        identifier = pending.pop()
        if identifier in nodes:
            continue
        state = machine.states[identifier]
        origin = origins.get(identifier)
        nodes[identifier] = {
            "mode": state.mode.value,
            "terminal": None if state.terminal is None else state.terminal.value,
            "output": None if state.output is None else expression_data(state.output),
            "origin": None
            if origin is None
            else {
                "plan": origin.plan,
                "state": origin.source_state,
                "invocation": origin.invocation,
                "boundary": origin.boundary,
            },
            "transitions": tuple(
                {
                    "transition": transition.id,
                    "target": transition.target,
                    "guard": expression_data(transition.guard),
                    "action": None
                    if transition.action is None
                    else {
                        "kind": "tool" if isinstance(transition.action, Call) else "decision",
                        "identifier": transition.action.tool
                        if isinstance(transition.action, Call)
                        else transition.action.specification.id,
                        "arguments": {
                            binding.name: expression_data(binding.value)
                            for binding in transition.action.arguments
                        },
                    },
                    "updates": tuple(
                        {"name": binding.name, "expression": expression_data(binding.value)}
                        for binding in transition.updates
                    ),
                }
                for transition in state.transitions
            ),
        }
        pending.extend(transition.target for transition in state.transitions)
    # Invocation paths distinguish repeated child calls and iteration occurrences.
    # Consumers may collapse a scope and expand its nodes by these references.
    scopes = (
        ()
        if compiled is None
        else tuple(
            {
                "invocation": scope.invocation,
                "plan": scope.plan,
                "nodes": tuple(
                    sorted(
                        identifier
                        for identifier in nodes
                        if origins[identifier].invocation[: len(scope.invocation)]
                        == scope.invocation
                    )
                ),
            }
            for scope in compiled.scopes
            if any(
                origins[identifier].invocation[: len(scope.invocation)] == scope.invocation
                for identifier in nodes
            )
        )
    )
    return freeze({"roots": tuple(roots), "nodes": nodes, "scopes": scopes})
