"""Derive complete, grouped next actions without model calls or plan mutation."""

from dataclasses import dataclass

from soteria.guidance.machine import Configuration, PlanMachine, TrackingError
from soteria.language.expressions import Record, evaluate
from soteria.language.plans import Call, DecisionSpec, evaluate_guards
from soteria.language.values import FrozenMap, freeze, value_key
from soteria.runtime.provenance import EvidenceExpression, evidence_data


@dataclass(frozen=True, slots=True)
class ActionOption:
    tool: str | None
    arguments: FrozenMap
    # Every matching route remains available for audit, even when rendered once.
    routes: tuple[tuple[str, str], ...]
    alternatives: int
    decision: DecisionSpec | None = None
    derivation: EvidenceExpression | None = None

    @property
    def key(self):
        identity = (
            ("tool", self.tool, value_key(self.arguments))
            if self.decision is None
            else ("decision", self.decision.id, value_key(self.arguments))
        )
        return (
            *identity,
            value_key(None if self.derivation is None else evidence_data(self.derivation)),
        )


@dataclass(frozen=True, slots=True)
class UnresolvedOption:
    state: str
    transition: str
    missing: tuple[str, ...]
    message: str


@dataclass(frozen=True, slots=True)
class Options:
    actions: tuple[ActionOption, ...]
    unresolved: tuple[UnresolvedOption, ...]


def next_options(machine: PlanMachine, frontier: tuple[Configuration, ...]) -> Options:
    groups: dict[tuple, list] = {}
    unresolved: set[UnresolvedOption] = set()
    for config in machine.close(frontier):
        state = machine.states[config.state]
        guards = evaluate_guards(state, config.bindings, machine.schema)
        for transition, guard in zip(state.transitions, guards, strict=True):
            if guard.error:
                raise TrackingError("guard_error", guard.error)
            if guard.known and not guard.is_true:
                continue
            action = transition.action
            if action is None:
                if guard.known:
                    try:
                        machine._successor(config, transition)
                    except TrackingError as exc:
                        if exc.code != "unresolved":
                            raise
                    else:
                        continue
                unresolved.add(
                    UnresolvedOption(
                        state.id,
                        transition.id,
                        tuple(sorted(guard.missing)),
                        "Routing requires additional or refreshed evidence",
                    )
                )
                continue
            values = {
                arg.name: evaluate(arg.value, config.bindings, machine.schema)
                for arg in action.arguments
            }
            for value in values.values():
                if value.error:
                    raise TrackingError("argument_error", value.error)
            missing = guard.missing.union(*(value.missing for value in values.values()))
            if missing:
                unresolved.add(
                    UnresolvedOption(
                        state.id,
                        transition.id,
                        tuple(sorted(missing)),
                        "Guard or arguments require evidence",
                    )
                )
                continue
            args = freeze({name: value.value for name, value in values.items()})
            spec = None if isinstance(action, Call) else action.specification
            recipe = machine.derivation(
                Record(tuple((arg.name, arg.value) for arg in action.arguments)), config
            )
            key = ActionOption(action.tool if spec is None else None, args, (), 0, spec, recipe).key
            group = groups.setdefault(key, [args, [], 0, spec, recipe])
            group[1].append((state.id, transition.id))
            group[2] += 1
    return Options(
        tuple(
            ActionOption(
                identifier if kind == "tool" else None,
                group[0],
                tuple(sorted(set(group[1]))),
                group[2],
                group[3],
                group[4],
            )
            for (kind, identifier, _, _), group in sorted(groups.items())
        ),
        tuple(sorted(unresolved, key=lambda item: (item.state, item.transition, item.missing))),
    )


@dataclass(frozen=True, slots=True)
class IndexedAction:
    id: str
    option: ActionOption


class ActionIndex:
    """Short references retain full typed arguments; removed IDs are never reused."""

    def __init__(self):
        self._counter = 0
        self._current: dict[str, ActionOption] = {}

    def update(self, actions: tuple[ActionOption, ...]) -> tuple[IndexedAction, ...]:
        previous = {option.key: identifier for identifier, option in self._current.items()}
        current = {}
        for action in actions:
            identifier = previous.get(action.key)
            if identifier is None:
                self._counter += 1
                identifier = f"a{self._counter}"
            current[identifier] = action
        self._current = current
        return tuple(IndexedAction(identifier, option) for identifier, option in current.items())

    def get(self, identifier: str) -> ActionOption:
        if identifier not in self._current:
            raise TrackingError("stale_action", "Action reference is absent or no longer current")
        return self._current[identifier]
