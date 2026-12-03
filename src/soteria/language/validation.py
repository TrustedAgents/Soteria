"""Structural and type validation before any plan is verified or executed."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from soteria.interfaces.policies import effect_schema
from soteria.interfaces.tools import ToolDefinition
from soteria.language.closure import shift_invariant, trace_clause
from soteria.language.expressions import Expr, dependencies, infer_type
from soteria.language.plans import (
    Call,
    Decide,
    DecisionSpec,
    ForEach,
    Invoke,
    PlanDefinition,
    Terminal,
)
from soteria.language.types import Primitive, SequenceType, Type


@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str
    message: str
    state: str = ""
    transition: str = ""


class PlanValidationError(ValueError):
    def __init__(self, diagnostics: tuple[Diagnostic, ...]):
        self.diagnostics = diagnostics
        super().__init__("; ".join(f"{item.code}: {item.message}" for item in diagnostics))


@dataclass(frozen=True, slots=True)
class PlanAnalysis:
    order: tuple[str, ...]
    schema: tuple[tuple[str, Type], ...]
    available: tuple[tuple[str, frozenset[str]], ...]


def validate_plan(
    plan: PlanDefinition,
    tools: Mapping[str, ToolDefinition],
    plans: Mapping[str, PlanDefinition] | None = None,
) -> PlanAnalysis:
    """Reject invalid graphs, signatures, and uses lacking a definition on every path.

    This is structural validity, not a proof of guards, contracts, or policies.
    All graph paths participate in definite assignment, even if a later verifier
    could establish that a particular guard is infeasible.
    """
    diagnostics: list[Diagnostic] = []
    plans = {} if plans is None else plans
    validate_decisions((plan,))

    def error(code: str, message: str, state: str = "", transition: str = "") -> None:
        diagnostics.append(Diagnostic(code, message, state, transition))

    if plan.contract.has_effect:
        message = effect_error(plan, tools)
        if message:
            error("invalid_effect", message)
    states = {state.id: state for state in plan.states}
    if len(states) != len(plan.states):
        error("duplicate_state", "State IDs must be unique")
    if plan.entry not in states:
        error("missing_entry", f"Entry state does not exist: {plan.entry}")
    predecessor_states: dict[str, set[str]] = {name: set() for name in states}
    transition_ids: set[str] = set()
    for state in plan.states:
        if state.terminal is None and not state.transitions:
            error("dead_end", "A nonterminal state needs an outgoing transition", state.id)
        for transition in state.transitions:
            if transition.id in transition_ids:
                error(
                    "duplicate_transition", "Transition IDs must be unique", state.id, transition.id
                )
            transition_ids.add(transition.id)
            if transition.target not in states:
                error(
                    "missing_target", f"Unknown state: {transition.target}", state.id, transition.id
                )
            else:
                predecessor_states[transition.target].add(state.id)
    try:
        canonical_graph = {name: tuple(sorted(predecessor_states[name])) for name in sorted(states)}
        order = tuple(TopologicalSorter(canonical_graph).static_order())
    except CycleError:
        error("cycle", "Plan control flow must be acyclic")
        order = ()
    if diagnostics:
        raise PlanValidationError(tuple(diagnostics))

    reachable: set[str] = set()
    pending = [plan.entry]
    while pending:
        name = pending.pop()
        if name not in reachable:
            reachable.add(name)
            pending.extend(item.target for item in states[name].transitions)
    for name in sorted(set(states) - reachable):
        error("unreachable", "State has no path from the entry", name)
    inputs = dict(plan.parameters.fields)
    locals_ = dict(plan.variables.fields)
    overlap = inputs.keys() & locals_.keys()
    if overlap:
        error("duplicate_variable", f"Inputs and local variables overlap: {sorted(overlap)}")
    if diagnostics:
        raise PlanValidationError(tuple(diagnostics))
    schema = {**inputs, **locals_}
    incoming: dict[str, list[frozenset[str]]] = {name: [] for name in states}
    incoming[plan.entry].append(frozenset(inputs))
    available_at: dict[str, frozenset[str]] = {}

    def check(
        expr: Expr,
        expected: Type,
        defined: set[str],
        state: str,
        transition: str = "",
        expression_schema: Mapping[str, Type] | None = None,
    ) -> None:
        try:
            actual = infer_type(expr, schema if expression_schema is None else expression_schema)
            if actual != expected:
                error("type_mismatch", f"Expected {expected!r}; got {actual!r}", state, transition)
            missing = dependencies(expr) - defined
            if missing:
                error(
                    "unbound_variable",
                    f"Not defined on every path: {sorted(missing)}",
                    state,
                    transition,
                )
        except (TypeError, ValueError) as exc:
            error("invalid_expression", str(exc), state, transition)

    for name in order:
        state = states[name]
        defined = set.intersection(*(set(names) for names in incoming[name]))
        available_at[name] = frozenset(defined)
        if state.terminal == Terminal.ACCEPT:
            check(state.output, plan.result, defined, name)
        for transition in state.transitions:
            check(transition.guard, Primitive.BOOL, defined, name, transition.id)
            after = defined.copy()
            action = transition.action
            if action is not None:
                argument_schema, argument_defined = schema, after
                if isinstance(action, ForEach):
                    if action.item in schema or action.index in schema:
                        error(
                            "iteration_scope",
                            "Iteration names cannot shadow plan variables",
                            name,
                            transition.id,
                        )
                    try:
                        collection_type = infer_type(action.collection, schema)
                        if not isinstance(collection_type, SequenceType):
                            raise TypeError("Iteration requires a sequence")
                        check(action.collection, collection_type, after, name, transition.id)
                        argument_schema = {
                            **schema,
                            action.item: collection_type.element,
                            action.index: Primitive.INT,
                        }
                        argument_defined = after | {action.item, action.index}
                    except (TypeError, ValueError) as exc:
                        error("invalid_collection", str(exc), name, transition.id)
                if isinstance(action, Call):
                    definition, identifier, expected = (
                        tools.get(action.tool),
                        action.tool,
                        ToolDefinition,
                    )
                    kind = "tool"
                elif isinstance(action, Decide):
                    definition, identifier, expected = (
                        action.specification,
                        action.specification.id,
                        DecisionSpec,
                    )
                    kind = "decision"
                else:
                    definition, identifier, expected = (
                        plans.get(action.plan),
                        action.plan,
                        PlanDefinition,
                    )
                    kind = "subplan"
                if not isinstance(definition, expected) or definition.id != identifier:
                    error(f"unknown_{kind}", f"Unknown {kind}: {identifier}", name, transition.id)
                else:
                    parameters = dict(definition.parameters.fields)
                    arguments = {arg.name: arg.value for arg in action.arguments}
                    if parameters.keys() != arguments.keys():
                        error(
                            "call_signature",
                            f"{kind.capitalize()} arguments do not match its schema",
                            name,
                            transition.id,
                        )
                    for arg_name in arguments.keys() & parameters.keys():
                        check(
                            arguments[arg_name],
                            parameters[arg_name],
                            argument_defined,
                            name,
                            transition.id,
                            argument_schema,
                        )
                    if action.bind is not None:
                        if action.bind not in locals_:
                            error(
                                "invalid_binding",
                                "Results must bind a declared local",
                                name,
                                transition.id,
                            )
                        elif locals_[action.bind] != (
                            SequenceType(definition.result)
                            if isinstance(action, ForEach)
                            else definition.result
                        ):
                            error(
                                "type_mismatch",
                                "Result binding has the wrong type",
                                name,
                                transition.id,
                            )
                        else:
                            after.add(action.bind)
            for update in transition.updates:
                if update.name not in locals_:
                    error(
                        "invalid_binding", "Updates must bind a declared local", name, transition.id
                    )
                else:
                    check(update.value, locals_[update.name], after, name, transition.id)
                    after.add(update.name)
            incoming[transition.target].append(frozenset(after))
    if diagnostics:
        raise PlanValidationError(tuple(diagnostics))
    return PlanAnalysis(order, tuple(sorted(schema.items())), tuple(sorted(available_at.items())))


def effect_error(plan: PlanDefinition, tools: Mapping[str, ToolDefinition]) -> str:
    """Why a plan's effect clause cannot be certified and used by a caller, or ``""``.

    The clause is proved over the rows of one invocation and assumed by callers
    over those rows at other positions of their trace. It must therefore be a
    Boolean condition over ``args``, ``result`` and ``added`` that reads added rows
    per tool and compares row indices only with each other.
    """
    try:
        schema = effect_schema(tools, plan.parameters, plan.result)
        if infer_type(plan.contract.effect, schema) != Primitive.BOOL:
            return "A plan effect clause must be boolean"
        clause = trace_clause(plan.contract.effect)
    except (TypeError, ValueError) as exc:
        return f"Invalid effect clause: {exc}"
    if not shift_invariant(clause):
        return (
            "An effect clause may compare the indices of added rows only with each other; "
            "their absolute values differ in every caller"
        )
    return ""


def validate_library(
    plans: Mapping[str, PlanDefinition], tools: Mapping[str, ToolDefinition]
) -> tuple[str, ...]:
    for identifier, plan in plans.items():
        if not isinstance(plan, PlanDefinition) or plan.id != identifier:
            raise PlanValidationError(
                (Diagnostic("plan_identity", "Library IDs must match their definitions"),)
            )
        validate_plan(plan, tools, plans)
    validate_decisions(plans.values())
    dependencies = {
        identifier: tuple(
            sorted(
                {
                    transition.action.plan
                    for state in plan.states
                    for transition in state.transitions
                    if isinstance(transition.action, (Invoke, ForEach))
                }
            )
        )
        for identifier, plan in sorted(plans.items())
    }
    try:
        return tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise PlanValidationError(
            (Diagnostic("recursive_subplan", "Subplan dependencies must be acyclic"),)
        ) from exc


def validate_decisions(plans):
    definitions = {}
    for plan in plans:
        for state in plan.states:
            for edge in state.transitions:
                if isinstance(edge.action, Decide):
                    spec = edge.action.specification
                    if spec.id in definitions and definitions[spec.id] != spec:
                        raise PlanValidationError(
                            (
                                Diagnostic(
                                    "decision_identity",
                                    f"Conflicting decision specifications: {spec.id}",
                                    state.id,
                                    edge.id,
                                ),
                            )
                        )
                    definitions[spec.id] = spec
    return definitions
