"""Pure plan execution primitives; tool dispatch and policy history live elsewhere."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from soteria.guidance.witnesses import available_expression
from soteria.interfaces.tools import ToolDefinition
from soteria.language.expressions import Expr, dependencies, evaluate
from soteria.language.names import require_name
from soteria.language.plans import (
    Call,
    Decide,
    PlanDefinition,
    Terminal,
    Transition,
    evaluate_guards,
)
from soteria.language.types import conforms
from soteria.language.validation import validate_decisions, validate_plan
from soteria.language.values import FrozenMap, Value, freeze, value_equal, value_key
from soteria.runtime.provenance import (
    EvidenceExpression,
    compose_evidence,
    evidence_data,
    evidence_from_data,
)


class TrackingError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class Step:
    transition: str
    call_id: str | None = None
    decision_id: str | None = None

    def __post_init__(self) -> None:
        require_name(self.transition)
        if self.call_id is not None:
            require_name(self.call_id)
        if self.decision_id is not None:
            require_name(self.decision_id)
        if self.call_id is not None and self.decision_id is not None:
            raise ValueError("A step cannot be both a tool call and a decision")


@dataclass(frozen=True, slots=True)
class Configuration:
    state: str
    bindings: FrozenMap
    # Observation dependencies support invalidation, not proof of argument derivation.
    observations: FrozenMap = FrozenMap()
    path: tuple[Step, ...] = ()
    provenance: FrozenMap = FrozenMap()

    def __post_init__(self) -> None:
        for attr in ("bindings", "observations", "provenance"):
            frozen = freeze(getattr(self, attr))
            if not isinstance(frozen, FrozenMap):
                raise TypeError(f"Configuration {attr} must be a record")
            object.__setattr__(self, attr, frozen)
        object.__setattr__(self, "path", tuple(self.path))

    @property
    def key(self) -> tuple:
        # A representative path is retained when equivalent configurations merge.
        return (
            self.state,
            value_key(self.bindings),
            value_key(self.observations),
            value_key(self.provenance),
        )


@dataclass(frozen=True, slots=True)
class Candidate:
    configuration: Configuration
    transition: str
    arguments: FrozenMap


@dataclass(frozen=True, slots=True)
class Matches:
    candidates: tuple[Candidate, ...]
    unresolved: tuple[Configuration, ...]


class PlanMachine:
    def __init__(
        self,
        plan: PlanDefinition,
        tools: Mapping[str, ToolDefinition],
        *,
        limit: int = 1024,
        argument_snapshots: tuple[str, ...] = (),
    ):
        if type(limit) is not int or limit < 1:
            raise ValueError("Frontier limit must be a positive integer")
        analysis = validate_plan(plan, tools)
        self.plan = plan
        self.tools = MappingProxyType(dict(tools))
        self.decisions = MappingProxyType(validate_decisions((plan,)))
        self.schema = MappingProxyType(dict(analysis.schema))
        self.states = MappingProxyType({state.id: state for state in plan.states})
        self.transitions = MappingProxyType(
            {t.id: t for state in plan.states for t in state.transitions}
        )
        self.next_observable = MappingProxyType(self._next_observable_actions(analysis.order))
        self.limit = limit
        self._argument_snapshots = frozenset(argument_snapshots)
        if not self._argument_snapshots <= dict(plan.variables.fields).keys():
            raise ValueError("Generated argument snapshots must name declared locals")

    def _next_observable_actions(self, order):
        """Index first observable actions through pure edges, never past a call.

        Guards are deliberately ignored: unknown values may enable either branch.
        This is a structural overapproximation, used only to rule out impossible
        alignments; it cannot assert that a matching action is enabled.
        """
        result = {}

        for identifier in reversed(order):
            actions = set()
            for transition in self.states[identifier].transitions:
                action = transition.action
                if action is None:
                    actions.update(result[transition.target])
                elif isinstance(action, Call):
                    actions.add((Call, action.tool))
                elif isinstance(action, Decide):
                    actions.add((Decide, action.specification.id))
            result[identifier] = frozenset(actions)
        return result

    def start(self, arguments: object) -> tuple[Configuration, ...]:
        args = freeze(arguments)
        if not conforms(args, self.plan.parameters):
            raise TrackingError("input_type", "Plan arguments do not match the parameter schema")
        result = evaluate(
            self.plan.contract.requires, {"args": args}, {"args": self.plan.parameters}
        )
        if not result.is_true:
            raise TrackingError(
                "precondition", result.error or "Plan precondition is not established"
            )
        provenance = freeze(
            {
                name: evidence_data(EvidenceExpression.from_value(value, self.schema[name]))
                for name, value in args.items()
            }
        )
        return self.close((Configuration(self.plan.entry, args, provenance=provenance),))

    def close(self, configurations: Iterable[Configuration]) -> tuple[Configuration, ...]:
        """Expand every enabled pure path and retain observable or unresolved frontiers."""
        pending = list(configurations)
        seen: set[tuple] = set()
        frontier: dict[tuple, Configuration] = {}
        while pending:
            config = pending.pop()
            if config.key in seen:
                continue
            seen.add(config.key)
            if len(seen) > self.limit:
                raise TrackingError(
                    "limit", "Frontier expansion exceeded its limit; tracking is incomplete"
                )
            state = self.states[config.state]
            if state.terminal is not None:
                frontier[config.key] = config
                continue
            guards = evaluate_guards(state, config.bindings, self.schema)
            keep = False
            enabled = False
            for transition, guard in zip(state.transitions, guards, strict=True):
                if guard.error:
                    raise TrackingError("guard_error", guard.error)
                if not guard.known:
                    keep = True
                elif guard.is_true:
                    enabled = True
                    if transition.action is None:
                        try:
                            pending.append(self._successor(config, transition))
                        except TrackingError as exc:
                            if exc.code != "unresolved":
                                raise
                            keep = True
                    else:
                        keep = True
            if not enabled and not keep:
                raise TrackingError("dead_end", f"No transition is enabled at {state.id}")
            if keep:
                frontier[config.key] = config
        return tuple(frontier[key] for key in sorted(frontier))

    def match(self, frontier: Iterable[Configuration], tool_id: str, arguments: object) -> Matches:
        """Find possible alignments, not authorization to execute the requested tool."""
        tool = self.tools.get(tool_id)
        args = freeze(arguments)
        if tool is None or not conforms(args, tool.parameters):
            raise TrackingError("call_schema", f"Unknown tool or invalid arguments: {tool_id}")
        return self._match(frontier, tool_id, args, Call)

    def match_decision(self, frontier, binding) -> Matches:
        spec = self.decisions.get(binding.decision)
        if (
            spec is None
            or not conforms(binding.arguments, spec.parameters)
            or not conforms(binding.result, spec.result)
        ):
            raise TrackingError("decision_schema", "Unknown decision or invalid inputs/output")
        schema = {"args": spec.parameters, "result": spec.result}
        scope = {"args": binding.arguments, "result": binding.result}
        for expr in (spec.contract.requires, spec.contract.ensures):
            check = evaluate(expr, scope, schema)
            if not check.is_true:
                raise TrackingError(
                    "decision_contract", check.error or "Decision conditions are not satisfied"
                )
        return self._match(frontier, binding.decision, binding.arguments, Decide)

    def _match(self, frontier, identifier, args, action_type):
        candidates = []
        unresolved: dict[tuple, Configuration] = {}
        for config in frontier:
            state = self.states[config.state]
            guards = evaluate_guards(state, config.bindings, self.schema)
            for transition, guard in zip(state.transitions, guards, strict=True):
                if guard.error:
                    raise TrackingError("guard_error", guard.error)
                if guard.known and not guard.is_true:
                    continue
                action = transition.action
                if action is None:
                    if (action_type, identifier) not in self.next_observable[transition.target]:
                        continue
                    if not guard.known:
                        unresolved[config.key] = config
                    else:
                        try:
                            self._successor(config, transition)
                        except TrackingError as exc:
                            if exc.code != "unresolved":
                                raise
                            unresolved[config.key] = config
                    continue
                if not isinstance(action, action_type):
                    continue
                if (
                    action.tool if isinstance(action, Call) else action.specification.id
                ) != identifier:
                    continue
                values = {
                    arg.name: evaluate(arg.value, config.bindings, self.schema)
                    for arg in action.arguments
                }
                errors = [value.error for value in values.values() if value.error]
                if errors:
                    raise TrackingError("argument_error", errors[0])
                if any(
                    value.known and not value_equal(value.value, args[name])
                    for name, value in values.items()
                ):
                    continue
                if not guard.known or any(not value.known for value in values.values()):
                    unresolved[config.key] = config
                else:
                    candidates.append(Candidate(config, transition.id, args))
        return Matches(tuple(candidates), tuple(unresolved[key] for key in sorted(unresolved)))

    def advance(self, candidate: Candidate, result: object, call_id: str) -> Configuration:
        """Consume exactly one successful call on one alternative, without routing ahead."""
        require_name(call_id)
        transition = self.transitions[candidate.transition]
        tool = self.tools[transition.action.tool]
        value = freeze(result)
        if not conforms(value, tool.result):
            raise TrackingError("result_type", "Tool result does not match its schema")
        scope = {"args": candidate.arguments, "result": value}
        schema = {"args": tool.parameters, "result": tool.result}
        for expression in (tool.contract.requires, tool.contract.ensures):
            check = evaluate(expression, scope, schema)
            if not check.is_true:
                raise TrackingError(
                    "tool_contract", check.error or "Tool contract is not satisfied"
                )
        return self._successor(candidate.configuration, transition, value, call_id)

    def advance_decision(self, candidate, binding):
        if candidate not in self.match_decision((candidate.configuration,), binding).candidates:
            raise TrackingError("decision_alignment", "Decision does not match this candidate")
        return self._successor(
            candidate.configuration,
            self.transitions[candidate.transition],
            binding.result,
            decision_id=binding.id,
        )

    def accepted(self, config: Configuration) -> Value:
        state = self.states[config.state]
        if state.terminal == Terminal.ERROR:
            raise TrackingError("integrity", state.failure)
        if state.terminal != Terminal.ACCEPT:
            raise TrackingError("not_accepting", "Configuration is not accepting")
        output = self._value(state.output, config.bindings)
        args = FrozenMap(
            tuple((name, config.bindings[name]) for name, _ in self.plan.parameters.fields)
        )
        check = evaluate(
            self.plan.contract.ensures,
            {"args": args, "result": output},
            {"args": self.plan.parameters, "result": self.plan.result},
        )
        if not check.is_true:
            raise TrackingError(
                "postcondition", check.error or "Plan postcondition is not established"
            )
        return output

    def invalidate(
        self, frontier: Iterable[Configuration], call_ids: set[str]
    ) -> tuple[Configuration, ...]:
        """Drop stale variable bindings while retaining completed path evidence."""
        updated = []
        for config in frontier:
            stale = {
                name
                for name, sources in config.observations.items()
                if call_ids.intersection(sources)
            }
            updated.append(
                Configuration(
                    config.state,
                    FrozenMap(
                        tuple(
                            (name, value)
                            for name, value in config.bindings.items()
                            if name not in stale
                        )
                    ),
                    FrozenMap(
                        tuple(
                            (name, value)
                            for name, value in config.observations.items()
                            if name not in stale
                        )
                    ),
                    config.path,
                    config.provenance,
                )
            )
        return tuple(updated)

    def _value(self, expr: Expr, bindings: FrozenMap) -> Value:
        result = evaluate(expr, bindings, self.schema)
        if result.error:
            raise TrackingError("expression_error", result.error)
        if not result.known:
            raise TrackingError("unresolved", f"Missing evidence: {sorted(result.missing)}")
        return result.value

    def derivation(self, expression: Expr, config: Configuration) -> EvidenceExpression:
        expression = available_expression(expression, config.bindings, self.schema)
        recipes = {
            name: evidence_from_data(config.provenance[name])
            if name in config.provenance
            else EvidenceExpression.from_value(config.bindings[name], self.schema[name])
            for name in dependencies(expression)
        }
        recipe = compose_evidence(expression, recipes)
        # Source-free computations have the same literal origin; preserve compact grouping.
        if not recipe.sources:
            from soteria.language.expressions import infer_type

            return EvidenceExpression.from_value(
                self._value(expression, config.bindings), infer_type(expression, self.schema)
            )
        return recipe

    def _successor(
        self,
        config: Configuration,
        transition: Transition,
        result: Value = None,
        call_id: str | None = None,
        decision_id: str | None = None,
    ) -> Configuration:
        values = dict(config.bindings)
        observations = dict(config.observations)
        provenance = dict(config.provenance)
        if transition.action is not None and transition.action.bind is not None:
            values[transition.action.bind] = result
            if decision_id is None:
                observations[transition.action.bind] = (call_id,)
                provenance[transition.action.bind] = evidence_data(
                    EvidenceExpression.from_result(call_id)
                )
            else:
                # A validated opaque answer does not certify tool-result derivation.
                provenance[transition.action.bind] = evidence_data(
                    EvidenceExpression.from_value(result, self.schema[transition.action.bind])
                )
                inputs = set().union(
                    *(dependencies(arg.value) for arg in transition.action.arguments)
                )
                observations[transition.action.bind] = tuple(
                    sorted(
                        {source for name in inputs for source in config.observations.get(name, ())}
                    )
                )
        for update in transition.updates:
            value = self._value(update.value, FrozenMap(tuple(values.items())))
            provenance[update.name] = evidence_data(
                self.derivation(
                    update.value,
                    Configuration(config.state, freeze(values), provenance=freeze(provenance)),
                )
            )
            sources = set().union(
                *(set(observations.get(name, ())) for name in dependencies(update.value))
            )
            values[update.name] = value
            # Invocation contracts refer to original arguments, not fresh world
            # observations. Only the trusted compiler allocates these private names.
            observations[update.name] = (
                () if update.name in self._argument_snapshots else tuple(sorted(sources))
            )
        return Configuration(
            transition.target,
            FrozenMap(tuple(values.items())),
            FrozenMap(tuple(observations.items())),
            config.path + (Step(transition.id, call_id, decision_id),),
            freeze(provenance),
        )
