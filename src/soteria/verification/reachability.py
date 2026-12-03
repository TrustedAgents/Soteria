"""Separate, scoped existential state inhabitation checks using Dafny.

Safety/nonblocking verification remains universal and independent. Failure to
prove an existential does not establish unreachability: that label requires a
second complete proof of its negation. This analysis describes successful,
contract-respecting plan paths; it does not assume that external tools terminate
or that arbitrary tool-result witnesses can be realized by a particular service.
"""

import re
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from itertools import islice, product

from soteria.language.compilation import CompilationError, compile_plan
from soteria.language.expressions import Literal, dependencies
from soteria.language.plans import ChoiceMode, Decide
from soteria.language.types import Primitive, SequenceType, conforms, mismatch
from soteria.language.validation import validate_plan
from soteria.language.values import FrozenMap, freeze
from soteria.runtime.evidence import intersects
from soteria.verification.dafny.expressions import ExpressionEncoder, TranslationError, conjunction
from soteria.verification.dafny.plans import verification_premises
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import (
    Assumption,
    Obligation,
    VerificationProgram,
    VerificationReport,
)


class ReachabilityStatus(str, Enum):
    REACHABLE = "reachable"
    UNREACHABLE = "unreachable"
    UNKNOWN = "unknown"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, slots=True)
class StateReachability:
    state: str
    source: FrozenMap
    status: ReachabilityStatus
    required: bool
    existence: VerificationReport | None = None
    absence: VerificationReport | None = None
    diagnostics: str = ""


@dataclass(frozen=True, slots=True)
class ReachabilityReport:
    scope: str
    premises: FrozenMap
    states: tuple[StateReachability, ...]

    @property
    def proved(self):
        return all(s.status == ReachabilityStatus.REACHABLE for s in self.states if s.required)


@dataclass
class _Path:
    values: dict
    availability: dict
    sources: dict
    observations: dict
    conditions: tuple[str, ...]
    binders: tuple[tuple[str, object], ...]

    def copy(self):
        return _Path(
            self.values.copy(),
            self.availability.copy(),
            self.sources.copy(),
            self.observations.copy(),
            self.conditions,
            self.binders,
        )


class _Encoder:
    def __init__(self, snapshot, original, task_type, bindings, context, history, scope, limit):
        self.compiled = compile_plan(
            original, {t.id: t for t in snapshot.tools}, {p.id: p for p in snapshot.plans}
        )
        self.plan = self.compiled.plan
        self.tools = {t.id: t for t in snapshot.tools}
        self.schema = dict(validate_plan(self.plan, self.tools).schema)
        self.states = {s.id: s for s in self.plan.states}
        self.encoder = ExpressionEncoder()
        self.seed_types = set()
        self.seed_examples = {}
        self.constants = {Primitive.INT: [-1, 0, 1], Primitive.STRING: [""]}
        self.collect_literals((self.plan, snapshot.tools))
        self.scope, self.limit = scope, limit
        self.visits, self.counter, self.total_characters = 0, 0, 0
        self.predicates = {s.id: [] for s in self.plan.states}
        self.snapshots = frozenset(self.compiled.argument_snapshots)
        self.premises = freeze(
            {
                **dict(
                    verification_premises(snapshot, original, task_type, bindings, context, history)
                ),
                "reachability_scope": scope,
                "reachability_model": "successful_contract_paths_v1",
                "reachability_expansion_limit": limit,
            }
        )
        library = {p.id: p for p in snapshot.plans}
        self.origins = dict(self.compiled.source_map["states"])
        self.required = {}
        for state in self.plan.states:
            origin = self.compiled.origin(state.id)
            definition = library.get(origin.plan, original) if origin.invocation else original
            authored = next((s for s in definition.states if s.id == origin.source_state), None)
            self.required[state.id] = state.id == self.plan.entry or (
                state.terminal is None
                and not origin.boundary
                and authored is not None
                and authored.terminal is None
            )
        e = self.encoder
        binders = (("inputs", self.plan.parameters),) if scope == "parameterized_inputs" else ()
        args = "inputs" if binders else e.value(bindings, self.plan.parameters)
        values = {
            name: e.field(args, self.plan.parameters, name)
            for name, _ in self.plan.parameters.fields
        }
        values.update({name: e.default(typ) for name, typ in self.plan.variables.fields})
        path = _Path(
            values,
            {name: "false" for name, _ in self.plan.variables.fields},
            {name: frozenset() for name, _ in self.plan.variables.fields},
            {},
            (),
            binders,
        )
        pre = e.encode(self.plan.contract.requires, {"args": self.plan.parameters}, {"args": args})
        path.conditions = (pre.defined, pre.available, pre.text)
        self.visit(self.plan.entry, path)

    def collect_literals(self, value):
        if isinstance(value, Literal):
            if value.type in self.constants:
                candidates = [value.value]
                if value.type == Primitive.INT:
                    candidates += [value.value - 1, value.value + 1]
                for item in candidates:
                    if item not in self.constants[value.type]:
                        self.constants[value.type].append(item)
        elif is_dataclass(value):
            for field in fields(value):
                self.collect_literals(getattr(value, field.name))
        elif isinstance(value, (tuple, list)):
            for item in value:
                self.collect_literals(item)

    def examples(self, typ):
        """Ground terms aid SMT instantiation; they never restrict the domain.

        These are proof hints, not a finite-state approximation. If the bounded
        hints do not suffice, the original existential remains unknown.
        """
        if typ in self.seed_examples:
            return self.seed_examples[typ]
        if typ == Primitive.BOOL:
            values = (False, True)
        elif typ == Primitive.UNIT:
            values = (None,)
        elif typ in self.constants:
            values = tuple(self.constants[typ][:32])
        elif isinstance(typ, SequenceType):
            values = ((),) + tuple((v,) for v in self.examples(typ.element)[:8])
        else:
            options = [self.examples(field) for _, field in typ.fields]
            rows = list(islice(product(*options), 64))
            # Include independent field changes even if the full Cartesian
            # product's initial prefix never varies an early field.
            baseline = tuple(items[0] for items in options)
            for index, items in enumerate(options):
                for item in items[1:8]:
                    rows.append(baseline[:index] + (item,) + baseline[index + 1 :])
            values = tuple(
                dict.fromkeys(
                    freeze(dict(zip((name for name, _ in typ.fields), row, strict=True)))
                    for row in rows
                )
            )[:128]
        self.seed_examples[typ] = values
        return values

    def encode(self, expr, path):
        return self.encoder.encode(expr, self.schema, path.values, availability=path.availability)

    def value(self, expr, path):
        value = self.encode(expr, path)
        path.conditions += (value.defined, value.available)
        return value.text

    @staticmethod
    def sources(expr, path):
        return frozenset().union(*(path.sources.get(name, ()) for name in dependencies(expr)))

    def visit(self, identifier, path):
        self.visits += 1
        if self.visits > self.limit:
            raise TranslationError("Reachability path expansion limit exceeded")
        predicate = conjunction(list(path.conditions))
        used = tuple(
            (name, typ) for name, typ in path.binders if re.search(r"\b" + name + r"\b", predicate)
        )
        if used:
            names = ", ".join(f"{name}: {self.encoder.type_name(typ)}" for name, typ in used)
            triggers = ", ".join(f"ReachSeed({name})" for name, _ in used)
            predicate = f"(exists {names} {{:trigger {triggers}}} :: {predicate})"
            self.seed_types.update(typ for _, typ in used)
        self.total_characters += len(predicate)
        if len(predicate) > 1_000_000 or self.total_characters > 10_000_000:
            raise TranslationError("Reachability expression size limit exceeded")
        self.predicates[identifier].append(predicate)
        state = self.states[identifier]
        exclusions = ()
        # Runtime evaluates every nondeterministic guard before selecting any
        # enabled edge. A sibling expression error blocks all alternatives, but
        # an unknown sibling may coexist with an enabled, usable transition.
        sibling_errors = (
            tuple(self.encode(edge.guard, path).defined for edge in state.transitions)
            if state.mode == ChoiceMode.NONDETERMINISTIC
            else ()
        )
        for edge in state.transitions:
            next_path = path.copy()
            guard = self.encode(edge.guard, path)
            next_path.conditions += (
                sibling_errors + exclusions + (guard.defined, guard.available, guard.text)
            )
            if state.mode == ChoiceMode.ORDERED:
                exclusions += (guard.defined, guard.available, f"!({guard.text})")
            action = edge.action
            if action is not None:
                definition = (
                    action.specification if isinstance(action, Decide) else self.tools[action.tool]
                )
                arguments = {b.name: self.value(b.value, next_path) for b in action.arguments}
                args = self.encoder.construct(definition.parameters, arguments)
                pre = self.encoder.encode(
                    definition.contract.requires, {"args": definition.parameters}, {"args": args}
                )
                next_path.conditions += (pre.defined, pre.available, pre.text)
                self.counter += 1
                output = f"result{self.counter}"
                next_path.binders += ((output, definition.result),)
                post = self.encoder.encode(
                    definition.contract.ensures,
                    {"args": definition.parameters, "result": definition.result},
                    {"args": args, "result": output},
                )
                next_path.conditions += (post.defined, post.available, post.text)
                if isinstance(action, Decide):
                    sources = frozenset().union(
                        *(self.sources(b.value, next_path) for b in action.arguments)
                    )
                else:
                    next_path.observations[self.counter] = definition.effects.reads
                    sources = frozenset((self.counter,))
                if action.bind is not None:
                    next_path.values[action.bind] = output
                    next_path.sources[action.bind] = sources
                    next_path.availability[action.bind] = "true"
            for update in edge.updates:
                text = self.value(update.value, next_path)
                sources = (
                    frozenset()
                    if update.name in self.snapshots
                    else self.sources(update.value, next_path)
                )
                next_path.values[update.name] = text
                next_path.sources[update.name] = sources
                next_path.availability[update.name] = "true"
            if action is not None and not isinstance(action, Decide):
                writes = self.tools[action.tool].effects.writes
                stale = {
                    index
                    for index, reads in next_path.observations.items()
                    if index != self.counter and intersects(writes, reads)
                }
                for name, sources in next_path.sources.items():
                    if sources & stale:
                        next_path.availability[name] = "false"
                        next_path.sources[name] = frozenset()
            self.visit(edge.target, next_path)

    def program(self, state, *, absence=False):
        predicate = " || ".join(f"({p})" for p in self.predicates[state]) or "false"
        if absence:
            predicate = f"!({predicate})"
        seeds = []
        for typ in sorted(self.seed_types, key=repr):
            for value in self.examples(typ):
                term = self.encoder.value(value, typ)
                seeds.append(f"  assert ReachSeed({term}) == {term};")
        prefix = (
            self.encoder.declarations
            + "\nfunction ReachSeed<T>(value: T): T { value }\n"
            + "\nghost method VerifyReachability() {\n"
            + "\n".join(seeds)
            + "\n"
        )
        assertion = prefix.count("\n") + 1
        return VerificationProgram(
            prefix + f"  assert {predicate};\n}}\n",
            (
                Obligation(
                    "reachability",
                    "state_absence" if absence else "state_inhabitation",
                    state,
                    self.scope,
                    (assertion,),
                ),
            ),
            (
                Assumption(
                    "reachability_model",
                    self.plan.id,
                    "Existential successful paths satisfying entry/tool/decision contracts, guards, updates, and freshness; policy safety is checked separately",
                ),
            ),
            self.premises,
            symbols=("VerifyReachability", *self.encoder.helper_symbols),
            source_map=self.compiled.source_map,
        )


def analyze_reachability(
    snapshot,
    plan,
    task_type,
    bindings,
    context=None,
    history=(),
    *,
    scope="concrete_session",
    runner=None,
    expansion_limit=4096,
):
    """Check state inhabitation without weakening independent safety obligations.

    ``parameterized_inputs`` quantifies over plan parameters while retaining the
    selected task/configuration/history scope. It is not a proof that a concrete
    session can execute branches excluded by its input. Resource limits report
    unsupported coverage; inconclusive solver outcomes always remain unknown.
    """
    if scope not in ("concrete_session", "parameterized_inputs"):
        raise ValueError("Unknown reachability scope")
    if type(expansion_limit) is not int or expansion_limit < 1:
        raise ValueError("Reachability expansion limit must be positive")
    bindings, context, history = (
        freeze(bindings),
        freeze({} if context is None else context),
        tuple(history),
    )
    if not conforms(context, snapshot.task(task_type).context):
        raise ValueError("Task context does not match its declared type")
    if scope == "concrete_session" and not conforms(bindings, plan.parameters):
        raise ValueError(
            "Plan bindings do not match its declared parameters: "
            + (mismatch(bindings, plan.parameters) or "the binding record is malformed")
        )
    backend = runner or DafnyRunner()
    try:
        encoder = _Encoder(
            snapshot, plan, task_type, bindings, context, history, scope, expansion_limit
        )
    except (TranslationError, CompilationError, RecursionError) as exc:
        premises = freeze(
            {
                **dict(
                    verification_premises(snapshot, plan, task_type, bindings, context, history)
                ),
                "reachability_scope": scope,
            }
        )
        return ReachabilityReport(
            scope,
            premises,
            tuple(
                StateReachability(
                    s.id,
                    freeze({"plan": plan.id, "source_state": s.id}),
                    ReachabilityStatus.UNSUPPORTED,
                    True,
                    diagnostics=str(exc),
                )
                for s in plan.states
                if s.terminal is None or s.id == plan.entry
            ),
        )
    checked = []
    for state in encoder.plan.states:
        if state.terminal is not None and state.id != encoder.plan.entry:
            continue
        program = encoder.program(state.id)
        existence = backend.verify(program)
        if existence.program != program:
            raise ValueError("Reachability verifier returned a report for a different program")
        absence = None
        if existence.proved:
            status = ReachabilityStatus.REACHABLE
        else:
            program = encoder.program(state.id, absence=True)
            absence = backend.verify(program)
            if absence.program != program:
                raise ValueError("Reachability verifier returned a report for a different program")
            status = (
                ReachabilityStatus.UNREACHABLE if absence.proved else ReachabilityStatus.UNKNOWN
            )
        checked.append(
            StateReachability(
                state.id,
                encoder.origins[state.id],
                status,
                encoder.required[state.id],
                existence,
                absence,
            )
        )
    return ReachabilityReport(scope, encoder.premises, tuple(checked))
