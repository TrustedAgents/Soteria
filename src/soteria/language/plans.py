"""Immutable plan graphs; nondeterministic choice is explicit in each state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

from soteria.language.expressions import (
    Evaluation,
    Expr,
    dependencies,
    evaluate,
    infer_type,
    literal,
    require_expr,
)
from soteria.language.locations import source_locations
from soteria.language.names import require_id, require_name
from soteria.language.types import Primitive, RecordType, Type, require_type
from soteria.language.values import FrozenMap, Value


class ChoiceMode(str, Enum):
    ORDERED = "ordered"
    NONDETERMINISTIC = "nondeterministic"


class Terminal(str, Enum):
    ACCEPT = "accept"
    HALT = "halt"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class Binding:
    name: str
    value: Expr

    def __post_init__(self) -> None:
        require_name(self.name)
        require_expr(self.value)


@dataclass(frozen=True, slots=True)
class Call:
    tool: str
    arguments: tuple[Binding, ...] = ()
    bind: str | None = None

    def __post_init__(self) -> None:
        require_id(self.tool)
        arguments = tuple(self.arguments)
        if any(not isinstance(arg, Binding) for arg in arguments):
            raise TypeError("Call arguments must be bindings")
        if len({arg.name for arg in arguments}) != len(arguments):
            raise ValueError("Duplicate call argument")
        if self.bind is not None:
            require_name(self.bind)
        object.__setattr__(self, "arguments", tuple(sorted(arguments, key=lambda item: item.name)))


@dataclass(frozen=True, slots=True)
class Invoke:
    plan: str
    arguments: tuple[Binding, ...] = ()
    bind: str | None = None

    def __post_init__(self):
        require_id(self.plan)
        arguments = tuple(self.arguments)
        if any(not isinstance(arg, Binding) for arg in arguments):
            raise TypeError("Subplan arguments must be bindings")
        if len({arg.name for arg in arguments}) != len(arguments):
            raise ValueError("Duplicate subplan argument")
        if self.bind is not None:
            require_name(self.bind)
        object.__setattr__(self, "arguments", tuple(sorted(arguments, key=lambda item: item.name)))


@dataclass(frozen=True, slots=True)
class ForEach:
    """Invoke a registered body once per sequence occurrence, in order."""

    plan: str
    collection: Expr
    arguments: tuple[Binding, ...] = ()
    item: str = "item"
    index: str = "index"
    bind: str | None = None
    max_items: int = 64

    def __post_init__(self) -> None:
        invocation = Invoke(self.plan, self.arguments, self.bind)
        require_expr(self.collection)
        require_name(self.item)
        require_name(self.index)
        if self.item == self.index:
            raise ValueError("Iteration item and index need distinct names")
        if type(self.max_items) is not int or self.max_items < 0:
            raise ValueError("Iteration bound must be a nonnegative integer")
        object.__setattr__(self, "arguments", invocation.arguments)


@dataclass(frozen=True, slots=True)
class Decide:
    specification: DecisionSpec
    arguments: tuple[Binding, ...] = ()
    bind: str | None = None

    def __post_init__(self):
        if not isinstance(self.specification, DecisionSpec):
            raise TypeError("Decisions require an explicit typed specification")
        normalized = Invoke(self.specification.id, self.arguments, self.bind)
        object.__setattr__(self, "arguments", normalized.arguments)


@dataclass(frozen=True, slots=True)
class Transition:
    id: str
    target: str
    guard: Expr = field(default_factory=lambda: literal(True))
    action: Call | Invoke | ForEach | Decide | None = None
    updates: tuple[Binding, ...] = ()

    def __post_init__(self) -> None:
        require_name(self.id)
        require_name(self.target)
        require_expr(self.guard)
        if self.action is not None and not isinstance(self.action, (Call, Invoke, ForEach, Decide)):
            raise TypeError("Unsupported plan action")
        updates = tuple(self.updates)
        if any(not isinstance(update, Binding) for update in updates):
            raise TypeError("Transition updates must be bindings")
        object.__setattr__(self, "updates", updates)


@dataclass(frozen=True, slots=True)
class State:
    id: str
    transitions: tuple[Transition, ...] = ()
    mode: ChoiceMode = ChoiceMode.ORDERED
    terminal: Terminal | None = None
    output: Expr | None = None
    failure: str = ""

    def __post_init__(self) -> None:
        require_name(self.id)
        if not isinstance(self.mode, ChoiceMode):
            raise TypeError("Unknown branch semantics")
        if self.terminal is not None and not isinstance(self.terminal, Terminal):
            raise TypeError("Unknown terminal outcome")
        transitions = tuple(self.transitions)
        if any(not isinstance(item, Transition) for item in transitions):
            raise TypeError("State transitions must use the plan language")
        object.__setattr__(self, "transitions", transitions)
        if self.terminal is not None and transitions:
            raise ValueError("Terminal states cannot have outgoing transitions")
        if self.terminal == Terminal.ACCEPT:
            if self.output is None:
                object.__setattr__(self, "output", literal(None))
            require_expr(self.output)
        elif self.output is not None:
            raise ValueError("Only accepting states declare an output")
        if type(self.failure) is not str or bool(self.failure) != (self.terminal == Terminal.ERROR):
            raise ValueError("An integrity-error terminal requires a nonempty failure reason")


@dataclass(frozen=True, slots=True)
class PlanContract:
    """``requires`` reads ``args``; ``ensures`` reads ``args`` and ``result``.

    ``effect`` describes the tool calls one invocation adds to the trace. It reads
    ``args``, ``result`` and ``added``, where ``added.attempts["tool"]`` and
    ``added.results["tool"]`` hold only the rows this invocation appends. Its types
    depend on the tool catalog, so ``validate_plan`` checks it
    (``soteria.effect_schema`` gives the schema).
    """

    requires: Expr = field(default_factory=lambda: literal(True))
    ensures: Expr = field(default_factory=lambda: literal(True))
    effect: Expr = field(default_factory=lambda: literal(True))

    @property
    def has_effect(self) -> bool:
        return self.effect != literal(True)


@dataclass(frozen=True, slots=True)
class DecisionSpec:
    """Plan-owned opaque computation; only its checked output guarantees are trusted."""

    id: str
    parameters: RecordType
    result: Type
    contract: PlanContract = field(default_factory=PlanContract)
    description: str = ""

    def __post_init__(self):
        require_id(self.id)
        if not isinstance(self.parameters, RecordType):
            raise TypeError("Decision parameters must form a record")
        require_type(self.result)
        if not isinstance(self.contract, PlanContract) or type(self.description) is not str:
            raise TypeError("Decision contract and description must use public types")
        if self.contract.has_effect:
            raise TypeError("A decision makes no tool calls; it cannot declare an effect clause")
        for expr, schema in (
            (self.contract.requires, {"args": self.parameters}),
            (self.contract.ensures, {"args": self.parameters, "result": self.result}),
        ):
            if infer_type(expr, schema) != Primitive.BOOL:
                raise TypeError("Decision contract conditions must be boolean")


@dataclass(frozen=True, slots=True)
class PlanDefinition:
    id: str
    entry: str
    states: tuple[State, ...]
    parameters: RecordType = field(default_factory=RecordType)
    variables: RecordType = field(default_factory=RecordType)
    result: Type = Primitive.UNIT
    contract: PlanContract = field(default_factory=PlanContract)
    version: str = "1"
    source_map: FrozenMap = FrozenMap()

    def __post_init__(self) -> None:
        require_id(self.id)
        require_name(self.entry)
        require_name(self.version)
        if not isinstance(self.parameters, RecordType) or not isinstance(
            self.variables, RecordType
        ):
            raise TypeError("Plan parameters and variables must form records")
        require_type(self.result)
        if not isinstance(self.contract, PlanContract):
            raise TypeError("Plan contract must use the public definition type")
        states = tuple(self.states)
        if any(not isinstance(state, State) for state in states):
            raise TypeError("Plan states must use the plan language")
        object.__setattr__(self, "states", states)
        object.__setattr__(
            self, "source_map", source_locations(self.source_map, {state.id for state in states})
        )
        pre_schema = {"args": self.parameters}
        post_schema = {**pre_schema, "result": self.result}
        for expr, schema in (
            (self.contract.requires, pre_schema),
            (self.contract.ensures, post_schema),
        ):
            if infer_type(expr, schema) != Primitive.BOOL:
                raise TypeError("Plan contract conditions must be boolean")
        require_expr(self.contract.effect)
        if not dependencies(self.contract.effect) <= {"args", "result", "added"}:
            raise TypeError("A plan effect clause reads only args, result and added")


def evaluate_guards(
    state: State, bindings: Mapping[str, Value], schema: Mapping[str, Type]
) -> tuple[Evaluation, ...]:
    """Evaluate only reachable ordered guards, or every nondeterministic guard.

    Boolean expression operations remain strict within each evaluated guard.
    An unknown/error in an earlier guard cannot authorize a later ordered branch.
    """
    if state.mode == ChoiceMode.NONDETERMINISTIC:
        return tuple(evaluate(item.guard, bindings, schema) for item in state.transitions)
    results = []
    blocked: Evaluation | None = None
    for item in state.transitions:
        result = blocked if blocked is not None else evaluate(item.guard, bindings, schema)
        results.append(result)
        if result.is_true:
            blocked = Evaluation(value=False)
        elif not result.known:
            blocked = result
    return tuple(results)
