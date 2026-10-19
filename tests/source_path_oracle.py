"""Finite source-level path enumeration, independent of compilation and tracking.

This deliberately expensive oracle enumerates future results before replaying
prefixes. It shares only the independently tested typed expression evaluator.
Fixtures use effect-free tools and finite declared result domains.
"""

from dataclasses import dataclass

from soteria.language.expressions import evaluate
from soteria.language.plans import Call, ChoiceMode, Decide, ForEach, Invoke, Terminal
from soteria.language.types import Primitive, SequenceType
from soteria.language.values import freeze, value_equal, value_key
from soteria.runtime.decisions import DecisionBinding
from soteria.runtime.events import Alignment, OutcomeStatus


@dataclass(frozen=True)
class Position:
    plan: str
    state: str
    invocation: tuple
    scopes: tuple

    @property
    def key(self):
        return self.plan, self.state, self.invocation, self.scopes


@dataclass(frozen=True)
class Observable:
    kind: str
    identifier: str
    arguments: object
    result: object
    position: Position


@dataclass(frozen=True)
class Path:
    steps: tuple
    terminal: Terminal
    output: object
    position: Position
    scopes: dict


def enumerate_source(plan, bindings, library, tools, domains, invocation=(), scopes=None):
    schema = dict(plan.parameters.fields + plan.variables.fields)
    states = {state.id: state for state in plan.states}
    scopes = dict(scopes or {})
    scopes[invocation] = (plan.id, freeze(bindings))

    def val(expr, values, types=None):
        result = evaluate(expr, values, schema if types is None else types)
        assert result.known and not result.error, result
        return result.value

    def position(state, current):
        return Position(
            plan.id,
            state,
            invocation,
            tuple(
                sorted(
                    (key, pid, value_key(values))
                    for key, (pid, values) in current.items()
                    if values
                )
            ),
        )

    def walk(state_id, values, current, steps):
        current = {**current, invocation: (plan.id, freeze(values))}
        state = states[state_id]
        here = position(state_id, current)
        if state.terminal is not None:
            output = val(state.output, values) if state.terminal == Terminal.ACCEPT else None
            yield Path(steps, state.terminal, output, here, current)
            return
        for edge in state.transitions:
            if not val(edge.guard, values):
                continue
            action = edge.action

            def resume(result, after, prefix):
                updated = dict(values)
                if action is not None and action.bind is not None:
                    updated[action.bind] = result
                for update in edge.updates:
                    updated[update.name] = val(update.value, updated)
                yield from walk(edge.target, updated, after, prefix)

            if action is None:
                yield from resume(None, current, steps)
            elif isinstance(action, (Call, Decide)):
                identifier = action.tool if isinstance(action, Call) else action.specification.id
                definition = tools[identifier] if isinstance(action, Call) else action.specification
                args = freeze({arg.name: val(arg.value, values) for arg in action.arguments})
                for result in domains[identifier]:
                    types = {"args": definition.parameters, "result": definition.result}
                    env = {"args": args, "result": result}
                    if not all(
                        val(expr, env, types)
                        for expr in (definition.contract.requires, definition.contract.ensures)
                    ):
                        continue
                    step = Observable(
                        "tool" if isinstance(action, Call) else "decision",
                        identifier,
                        args,
                        result,
                        here,
                    )
                    yield from resume(result, current, steps + (step,))
            elif isinstance(action, Invoke):
                args = {arg.name: val(arg.value, values) for arg in action.arguments}
                for child in enumerate_source(
                    library[action.plan],
                    args,
                    library,
                    tools,
                    domains,
                    invocation + (edge.id,),
                    current,
                ):
                    if child.terminal == Terminal.ACCEPT:
                        yield from resume(child.output, child.scopes, steps + child.steps)
                    else:
                        yield Path(
                            steps + child.steps, child.terminal, None, child.position, child.scopes
                        )
            elif isinstance(action, ForEach):
                collection = val(action.collection, values)
                assert len(collection) <= action.max_items  # Separate tests cover bounds/errors.
                element_type = library[action.plan].parameters

                def iterate(index, outputs, after, prefix):
                    if index == len(collection):
                        yield from resume(tuple(outputs), after, prefix)
                        return
                    env = {**values, action.item: collection[index], action.index: index}
                    # Infer the source element type from the declared collection expression.
                    from soteria.language.expressions import infer_type

                    typ = infer_type(action.collection, schema)
                    assert isinstance(typ, SequenceType)
                    types = {**schema, action.item: typ.element, action.index: Primitive.INT}
                    args = {arg.name: val(arg.value, env, types) for arg in action.arguments}
                    assert set(args) == dict(element_type.fields).keys()
                    for child in enumerate_source(
                        library[action.plan],
                        args,
                        library,
                        tools,
                        domains,
                        invocation + (edge.id, f"occurrence_{index}"),
                        after,
                    ):
                        if child.terminal == Terminal.ACCEPT:
                            yield from iterate(
                                index + 1,
                                outputs + (child.output,),
                                child.scopes,
                                prefix + child.steps,
                            )
                        else:
                            yield Path(
                                prefix + child.steps,
                                child.terminal,
                                None,
                                child.position,
                                child.scopes,
                            )

                yield from iterate(0, (), current, steps)
            else:
                raise AssertionError(type(action))
            if state.mode == ChoiceMode.ORDERED:
                break

    return tuple(walk(plan.entry, dict(bindings), scopes, ()))


def replay(paths, events):
    active = [(path, 0, ()) for path in paths]
    for event in events:
        decision = isinstance(event, DecisionBinding)
        if not decision and (
            event.request.alignment == Alignment.OFF_PLAN
            or event.outcome.status != OutcomeStatus.SUCCESS
        ):
            continue
        kind = "decision" if decision else "tool"
        identifier = event.decision if decision else event.request.tool
        args = event.arguments if decision else event.request.arguments
        result = event.result if decision else event.outcome.result
        identity = event.id if decision else event.request.id
        matches = [
            (path, offset, evidence)
            for path, offset, evidence in active
            if offset < len(path.steps)
            and path.steps[offset].kind == kind
            and path.steps[offset].identifier == identifier
            and value_equal(path.steps[offset].arguments, args)
        ]
        if matches:
            active = [
                (path, offset + 1, evidence + ((kind, identity),))
                for path, offset, evidence in matches
                if value_equal(path.steps[offset].result, result)
            ]
        elif decision:
            return None  # Rejected decision; the caller retains the prior prefix.
    return active


def expected(active):
    positions, actions, acceptances = set(), set(), set()
    for path, offset, evidence in active:
        if offset < len(path.steps):
            step = path.steps[offset]
            positions.add(step.position.key)
            actions.add((step.kind, step.identifier, value_key(step.arguments)))
        else:
            positions.add(path.position.key)
            if path.terminal == Terminal.ACCEPT:
                acceptances.add((value_key(path.output), evidence))
    return positions, actions, acceptances
