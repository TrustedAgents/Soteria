"""Compile scoped subplans into one auditable acyclic execution graph."""

from dataclasses import dataclass, replace

from soteria.language.expressions import Operation, Operator, Record, Variable, infer_type, literal
from soteria.language.plans import (
    Binding,
    Call,
    Decide,
    ForEach,
    Invoke,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.substitution import names, substitute
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.language.validation import validate_library, validate_plan
from soteria.language.values import FrozenMap, freeze

COMPILER_VERSION = "4"


class CompilationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class StateOrigin:
    state: str
    plan: str
    source_state: str
    invocation: tuple[str, ...] = ()
    boundary: str = ""
    span: FrozenMap = FrozenMap()


@dataclass(frozen=True, slots=True)
class Scope:
    invocation: tuple[str, ...]
    plan: str
    variables: tuple[tuple[str, str], ...]
    return_variable: str | None = None
    argument_snapshot: str | None = None


@dataclass(frozen=True, slots=True)
class CompiledPlan:
    plan: PlanDefinition
    origins: tuple[StateOrigin, ...]
    scopes: tuple[Scope, ...]
    argument_snapshots: tuple[str, ...] = ()

    @property
    def source_map(self):
        return freeze(
            {
                "states": {
                    item.state: {
                        "plan": item.plan,
                        "source_state": item.source_state,
                        "invocation": item.invocation,
                        "boundary": item.boundary,
                        "span": item.span,
                    }
                    for item in self.origins
                },
                "transitions": {
                    edge.id: state.id for state in self.plan.states for edge in state.transitions
                },
                "scopes": tuple(
                    {
                        "invocation": scope.invocation,
                        "plan": scope.plan,
                        "variables": dict(scope.variables),
                        "return_variable": scope.return_variable,
                        "argument_snapshot": scope.argument_snapshot,
                    }
                    for scope in self.scopes
                ),
                "argument_snapshots": self.argument_snapshots,
            }
        )

    def origin(self, state: str) -> StateOrigin:
        for item in self.origins:
            if item.state == state:
                return item
        raise KeyError(state)


def compile_plan(
    root: PlanDefinition, tools, plans=None, *, state_limit: int = 10000, summaries=None
) -> CompiledPlan:
    """Inline registered bodies; their contracts are checked, not assumed.

    Invocations always resolve against the supplied library. A candidate root
    does not replace a registered definition with the same ID. Distinct call sites
    receive distinct scopes and control locations, even when arguments are equal.
    """
    if type(state_limit) is not int or state_limit < 1:
        raise ValueError("Compiled state limit must be a positive integer")
    plans = {} if plans is None else dict(plans)
    try:
        validate_library(plans, tools)
        validate_plan(root, tools, plans)
        builder = _Compiler(root, plans, state_limit, summaries)
        result = builder.compile()
        validate_plan(result.plan, tools)
    except RecursionError as exc:
        raise CompilationError("Subplan compilation nesting limit exceeded") from exc
    return result


def _expressions(plan):
    yield plan.contract.requires
    yield plan.contract.ensures
    if plan.contract.has_effect:
        yield plan.contract.effect
    for state in plan.states:
        if state.output is not None:
            yield state.output
        for transition in state.transitions:
            yield transition.guard
            for binding in transition.updates:
                yield binding.value
            if transition.action is not None:
                if isinstance(transition.action, ForEach):
                    yield transition.action.collection
                for binding in transition.action.arguments:
                    yield binding.value


class _Compiler:
    def __init__(self, root, library, limit, summaries=None):
        self.root, self.library, self.limit = root, library, limit
        # Used only by the trusted verifier after certifying these contracts.
        # Runtime compilation always retains the original invocation bodies.
        self.summaries = {} if summaries is None else dict(summaries)
        self.states, self.origins, self.scopes = [], [], []
        self.snapshots = []
        self.variables = dict(root.variables.fields)
        self.reserved = set(dict(root.parameters.fields)) | set(self.variables)
        for plan in (root, *library.values()):
            self.reserved.update(name for name, _ in plan.parameters.fields + plan.variables.fields)
            for state in plan.states:
                for edge in state.transitions:
                    if isinstance(edge.action, ForEach):
                        self.reserved.update((edge.action.item, edge.action.index))
            for expr in _expressions(plan):
                self.reserved.update(names(expr))
        self.used_states = {state.id for state in root.states}
        self.used_edges = {edge.id for state in root.states for edge in state.transitions}
        self.counters = {"state": 0, "edge": 0, "local": 0}

    def fresh(self, kind):
        used = {"state": self.used_states, "edge": self.used_edges, "local": self.reserved}[kind]
        while True:
            value = f"_soteria_{kind}_{self.counters[kind]}"
            self.counters[kind] += 1
            if value not in used:
                used.add(value)
                return value

    def local(self, typ):
        name = self.fresh("local")
        self.variables[name] = typ
        return name

    def expr(self, expr, environment):
        return substitute(
            expr,
            {name: Variable(target) for name, target in environment.items()},
            avoid=frozenset(self.reserved),
        )

    def add(self, state, plan, source, invocation, boundary=""):
        if len(self.states) >= self.limit:
            raise CompilationError("Compiled state limit exceeded; no partial graph is admitted")
        self.states.append(state)
        self.origins.append(
            StateOrigin(
                state.id,
                plan.id,
                source,
                invocation,
                boundary,
                plan.source_map.get(source, FrozenMap()),
            )
        )

    def compile(self):
        environment = {
            name: name for name, _ in self.root.parameters.fields + self.root.variables.fields
        }
        locations = {state.id: state.id for state in self.root.states}
        self.scopes.append(Scope((), self.root.id, tuple(sorted(environment.items()))))
        self.inline(self.root, environment, locations, (), None, None)
        # A child that never returns can make a caller continuation unreachable.
        # Remove only graph-unreachable generated nodes, never guard alternatives.
        graph = {state.id: state for state in self.states}
        reachable, pending = set(), [self.root.entry]
        while pending:
            identifier = pending.pop()
            if identifier not in reachable:
                reachable.add(identifier)
                pending.extend(edge.target for edge in graph[identifier].transitions)
        plan = replace(
            self.root,
            states=tuple(state for state in self.states if state.id in reachable),
            variables=RecordType(tuple(self.variables.items())),
            source_map=FrozenMap(),  # Generated states use the explicit origins above.
        )
        return CompiledPlan(
            plan,
            tuple(origin for origin in self.origins if origin.state in reachable),
            tuple(self.scopes),
            tuple(self.snapshots),
        )

    def inline(self, plan, environment, locations, invocation, return_variable, return_target):
        for state in sorted(plan.states, key=lambda item: item.id):
            identifier = locations[state.id]
            if state.terminal is not None:
                if state.terminal == Terminal.ACCEPT and return_target is not None:
                    terminal = State(
                        identifier,
                        (
                            Transition(
                                self.fresh("edge"),
                                return_target,
                                updates=(
                                    Binding(return_variable, self.expr(state.output, environment)),
                                ),
                            ),
                        ),
                    )
                else:
                    terminal = replace(
                        state,
                        id=identifier,
                        output=None
                        if state.output is None
                        else self.expr(state.output, environment),
                    )
                self.add(terminal, plan, state.id, invocation)
                continue
            edges = []
            for transition in state.transitions:
                edge_id = transition.id if not invocation else self.fresh("edge")
                updates = tuple(
                    Binding(environment[item.name], self.expr(item.value, environment))
                    for item in transition.updates
                )
                target, action = locations[transition.target], transition.action
                guard = self.expr(transition.guard, environment)
                if isinstance(action, ForEach):
                    target = self.iterate(
                        plan, state.id, transition, environment, invocation, target, updates
                    )
                    action, updates = None, ()
                elif isinstance(action, Invoke):
                    if action.plan in self.summaries:
                        self.scopes.append(Scope(invocation + (transition.id,), action.plan, ()))
                        action = Decide(
                            self.summaries[action.plan],
                            tuple(
                                Binding(item.name, self.expr(item.value, environment))
                                for item in action.arguments
                            ),
                            None if action.bind is None else environment[action.bind],
                        )
                    else:
                        target = self.invoke(
                            plan, state.id, transition, environment, invocation, target, updates
                        )
                        action, updates = None, ()
                elif isinstance(action, (Call, Decide)):
                    action = replace(
                        action,
                        arguments=tuple(
                            Binding(item.name, self.expr(item.value, environment))
                            for item in action.arguments
                        ),
                        bind=None if action.bind is None else environment[action.bind],
                    )
                edges.append(Transition(edge_id, target, guard, action, updates))
            self.add(
                replace(state, id=identifier, transitions=tuple(edges)), plan, state.id, invocation
            )

    def boundary(self, identifier, condition, target, updates, plan, invocation, kind):
        failure = self.fresh("state")
        self.add(
            State(failure, terminal=Terminal.ERROR, failure=f"{plan.id}: {kind} failed"),
            plan,
            "",
            invocation,
            kind + "_failure",
        )
        self.add(
            State(
                identifier,
                (
                    Transition(self.fresh("edge"), target, condition, updates=updates),
                    Transition(self.fresh("edge"), failure),
                ),
            ),
            plan,
            "",
            invocation,
            kind,
        )

    def invoke(self, parent, source_state, transition, caller, invocation, target, updates):
        action = transition.action
        child = self.library[action.plan]
        invocation = invocation + (transition.id,)
        if child.id in self.summaries:
            identifier = self.fresh("state")
            self.scopes.append(Scope(invocation, child.id, ()))
            self.add(
                State(
                    identifier,
                    (
                        Transition(
                            self.fresh("edge"),
                            target,
                            action=Decide(
                                self.summaries[child.id],
                                tuple(
                                    Binding(item.name, self.expr(item.value, caller))
                                    for item in action.arguments
                                ),
                                None if action.bind is None else caller[action.bind],
                            ),
                            updates=updates,
                        ),
                    ),
                ),
                parent,
                source_state,
                invocation,
                "certified_summary",
            )
            return identifier
        environment = {
            name: self.local(typ) for name, typ in child.parameters.fields + child.variables.fields
        }
        locations = {
            state.id: self.fresh("state")
            for state in sorted(child.states, key=lambda item: item.id)
        }
        returned = self.local(child.result)
        initialize, precondition, postcondition = (self.fresh("state") for _ in range(3))
        argument_value = Record(
            tuple((name, Variable(environment[name])) for name, _ in child.parameters.fields)
        )
        argument_snapshot = self.local(child.parameters)
        self.snapshots.append(argument_snapshot)
        self.scopes.append(
            Scope(
                invocation,
                child.id,
                tuple(sorted(environment.items())),
                returned,
                argument_snapshot,
            )
        )
        arguments = Variable(argument_snapshot)
        requires = substitute(
            child.contract.requires, {"args": arguments}, avoid=frozenset(self.reserved)
        )
        ensures = substitute(
            child.contract.ensures,
            {"args": arguments, "result": Variable(returned)},
            avoid=frozenset(self.reserved),
        )
        self.add(
            State(
                initialize,
                (
                    Transition(
                        self.fresh("edge"),
                        precondition,
                        updates=tuple(
                            Binding(environment[item.name], self.expr(item.value, caller))
                            for item in action.arguments
                        )
                        + (Binding(argument_snapshot, argument_value),),
                    ),
                ),
            ),
            parent,
            source_state,
            invocation,
            "arguments",
        )
        self.boundary(
            precondition, requires, locations[child.entry], (), child, invocation, "requires"
        )
        returned_updates = (
            () if action.bind is None else (Binding(caller[action.bind], Variable(returned)),)
        ) + updates
        self.boundary(
            postcondition, ensures, target, returned_updates, child, invocation, "ensures"
        )
        self.inline(child, environment, locations, invocation, returned, postcondition)
        return initialize

    def iterate(self, parent, source_state, transition, caller, invocation, target, updates):
        action = transition.action
        if action.max_items > self.limit:
            raise CompilationError("Iteration bound exceeds compiled state limit")
        invocation = invocation + (transition.id,)
        collection = self.expr(action.collection, caller)
        collection_type = infer_type(
            collection, {**dict(self.root.parameters.fields), **self.variables}
        )
        source = self.local(collection_type)
        item, index = self.local(collection_type.element), self.local(Primitive.INT)
        loop_caller = {**caller, action.item: item, action.index: index}
        returned, aggregate = None, None
        initialize_updates = (Binding(source, collection),)
        finish_updates = updates
        body_updates = ()
        if action.bind is not None:
            result_type = self.library[action.plan].result
            returned, aggregate = self.local(result_type), self.local(SequenceType(result_type))
            loop_caller[returned] = returned
            initialize_updates += (Binding(aggregate, literal((), SequenceType(result_type))),)
            body_updates = (
                Binding(
                    aggregate,
                    Operation(
                        Operator.CONCAT,
                        (
                            Variable(aggregate),
                            Operation(Operator.SINGLETON, (Variable(returned),)),
                        ),
                    ),
                ),
            )
            finish_updates = (Binding(caller[action.bind], Variable(aggregate)),) + updates
        initialize, bound, finish = (self.fresh("state") for _ in range(3))
        checks = tuple(self.fresh("state") for _ in range(action.max_items)) + (finish,)
        length = Operation(Operator.LENGTH, (Variable(source),))
        self.add(
            State(initialize, (Transition(self.fresh("edge"), bound, updates=initialize_updates),)),
            parent,
            source_state,
            invocation,
            "collection",
        )
        self.boundary(
            bound,
            Operation(Operator.LE, (length, literal(action.max_items))),
            checks[0],
            (),
            parent,
            invocation,
            "iteration_bound",
        )
        self.add(
            State(finish, (Transition(self.fresh("edge"), target, updates=finish_updates),)),
            parent,
            source_state,
            invocation,
            "iteration_return",
        )
        for position in range(action.max_items):
            occurrence = f"occurrence_{position}"
            body_transition = Transition(
                occurrence,
                checks[position + 1],
                action=Invoke(action.plan, action.arguments, returned),
            )
            entry = self.invoke(
                parent,
                source_state,
                body_transition,
                loop_caller,
                invocation,
                checks[position + 1],
                body_updates,
            )
            self.add(
                State(
                    checks[position],
                    (
                        Transition(
                            self.fresh("edge"),
                            entry,
                            Operation(Operator.LT, (literal(position), length)),
                            updates=(
                                Binding(
                                    item,
                                    Operation(Operator.AT, (Variable(source), literal(position))),
                                ),
                                Binding(index, literal(position)),
                            ),
                        ),
                        Transition(self.fresh("edge"), finish),
                    ),
                ),
                parent,
                source_state,
                invocation + (occurrence,),
                "iteration",
            )
        return initialize
