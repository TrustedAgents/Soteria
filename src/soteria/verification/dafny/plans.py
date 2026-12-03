"""Universal safety and nonblocking checks for the acyclic plan fragment."""

import re
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache
from threading import Lock

from soteria.interfaces.configuration import ConfigurationSnapshot
from soteria.interfaces.policies import CheckPhase
from soteria.language.closure import (
    conjuncts,
    decided_by_history,
    element_reads,
    log_reads,
    prefix_closed,
    settled_by_certificate,
    shift_invariant,
    trace_clause,
    usable_postcondition,
)
from soteria.language.compilation import COMPILER_VERSION, CompilationError, compile_plan
from soteria.language.compilation import _expressions as plan_expressions
from soteria.language.encoding import LANGUAGE_VERSION
from soteria.language.expressions import (
    Field,
    Literal,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Record,
    Variable,
    dependencies,
    literal,
)
from soteria.language.plan_encoding import plan_data
from soteria.language.plans import (
    Call,
    ChoiceMode,
    Decide,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import conforms, mismatch
from soteria.language.validation import validate_plan
from soteria.language.values import fingerprint, freeze
from soteria.runtime.checks import CheckStatus, PolicyChecker, check_outcome, check_precondition
from soteria.runtime.events import CallEvent, event_data
from soteria.runtime.evidence import intersects
from soteria.runtime.provenance_checks import check_argument_sources
from soteria.verification.dafny.expressions import (
    SETTLED,
    ExpressionEncoder,
    Tail,
    TranslationError,
    conjunction,
)
from soteria.verification.dafny.lineage import DECLARATIONS as LINEAGE_DECLARATIONS
from soteria.verification.dafny.lineage import LineageEncoder
from soteria.verification.dafny.traces import TraceEncoder
from soteria.verification.reports import Assumption, Obligation, VerificationProgram

BACKEND_VERSION = "15"
TERMINAL = "terminal"
# Why a rule is skipped (design D23).
UNREAD = "The plan calls no tool this rule reads"
UNCONSTRAINED = "The plan calls no tool this rule constrains"
# "graph" emits each state once (paper A.3). "paths" duplicates every suffix below a
# join, one copy per path; it is kept only as a measurement baseline.
ENCODINGS = ("graph", "paths")
_APPEND = "//@append "
# A large proof is checked in parts (design D28). One solver query for a whole
# plan grows faster than the plan: the 422 assertions of a round-trip booking
# took 41 s together and 17 s in parts of 20. A small proof stays in one piece,
# since every part pays the solver's start-up.
SPLIT_EVERY = 20
SPLIT_ABOVE = 120
_SPLIT = "//@split"


@dataclass(frozen=True, slots=True)
class SummaryEffect:
    """What a certified sub-plan can add to its caller's trace (design D20).

    ``accept``, ``halt`` and ``failure`` are the frames of its three kinds of exit:
    the ``(log, tool)`` pairs that exit can append to, or ``None`` when the
    sub-plan has no such exit. ``finish`` names the task's finish rules, other than
    prefix-closed ones, that the certificate proved at accepting exits. ``effect``
    is the declared effect clause as a trace formula over ``args`` and ``result``.

    A caller assumes these clauses over the rows the call adds, and over nothing
    else: a rule proved for the sub-plan's own rows says nothing about the
    caller's earlier ones.
    """

    accept: frozenset
    halt: frozenset | None = None
    failure: frozenset | None = None
    finish: tuple[str, ...] = ()
    effect: object = literal(True)


@lru_cache(maxsize=4096)
def _closed(formula) -> bool:
    return prefix_closed(formula)


@lru_cache(maxsize=4096)
def _lifts(formula) -> bool:
    """Whether a formula proved for a sub-plan's own rows holds for them in any caller."""
    return shift_invariant(formula)


@lru_cache(maxsize=4096)
def _settles(formula) -> tuple:
    return settled_by_certificate(formula)


@lru_cache(maxsize=4096)
def _triggers(formula) -> frozenset[str]:
    """Tools whose calls a formula constrains: its top-level quantified logs."""
    if isinstance(formula, Operation) and formula.operator == Operator.AND:
        return frozenset().union(*(_triggers(operand) for operand in formula.operands))
    if (
        isinstance(formula, Quantifier)
        and isinstance(formula.source, Field)
        and isinstance(formula.source.record, Variable)
        and formula.source.record.name in ("attempts", "results")
    ):
        return frozenset((formula.source.name,))
    return frozenset()


def policy_placements(spec) -> tuple[str, ...]:
    """Where a formula is asserted: obligation phase labels, in emission order.

    A prefix-closed formula is asserted once at each terminal (accepting or
    halting) state; that covers every call boundary on the path. Any other formula
    keeps its declared call-boundary checks, and also gets a terminal check when it
    has the finish phase, since a clean halt requires finish rules too.
    """
    closed = _closed(spec.formula)
    placements = ()
    if closed or CheckPhase.FINISH in spec.phases:
        placements += (TERMINAL,)
    if not closed:
        placements += tuple(
            phase.value
            for phase in spec.phases
            if phase in (CheckPhase.BEFORE_CALL, CheckPhase.AFTER_CALL)
        )
    return placements


class _HistoryChecks:
    """Runtime check results at each recorded boundary of one history."""

    def __init__(self, snapshot, task_type, context):
        self.lock = Lock()
        self.checker = PolicyChecker(snapshot, task_type, context)
        self.tools = {tool.id: tool for tool in snapshot.tools}
        self.events: list[CallEvent] = []
        self.records: list[tuple] = []

    def extend(self, event):
        tool = self.tools[event.request.tool]
        arguments = event.request.arguments
        records = [
            (
                "history_contract",
                f"{event.index}:before_call",
                (check_precondition(tool, arguments),),
            ),
            (
                "history_contract",
                f"{event.index}:after_call",
                tuple(check_outcome(tool, arguments, event.outcome)),
            ),
            (
                "history_policy",
                f"{event.index}:before_call",
                self.checker.check_current(CheckPhase.BEFORE_CALL, pending=event.request),
            ),
        ]
        self.checker.append(event)
        records.append(
            (
                "history_policy",
                f"{event.index}:after_call",
                self.checker.check_current(CheckPhase.AFTER_CALL),
            )
        )
        self.events.append(event)
        self.records.append(tuple(records))


_HISTORY_CHECKS: OrderedDict[tuple, _HistoryChecks] = OrderedDict()
_HISTORY_LOCK = Lock()
_HISTORY_CACHE_SIZE = 32


def history_checks(snapshot, task_type, context, history) -> tuple[tuple, ...]:
    """Per-event check records for ``history``, reusing work across verifications.

    The records are a pure function of the configuration, task, context, and event
    sequence. Successive verifications in one session share a growing prefix, so a
    cached entry is extended with only the new events; any other history starts a
    new entry.
    """
    key = snapshot.fingerprint, task_type, fingerprint(freeze(context))
    with _HISTORY_LOCK:
        entry = _HISTORY_CHECKS.get(key)
        if entry is not None:
            _HISTORY_CHECKS.move_to_end(key)
    if entry is not None:
        with entry.lock:
            shared = 0
            for known, event in zip(entry.events, history):
                if known is not event and known != event:
                    break
                shared += 1
            if shared == len(history):
                return tuple(entry.records[: len(history)])
            if shared == len(entry.events):
                for event in history[shared:]:
                    entry.extend(event)
                return tuple(entry.records)
    entry = _HistoryChecks(snapshot, task_type, context)
    with entry.lock:
        for event in history:
            entry.extend(event)
        result = tuple(entry.records)
    with _HISTORY_LOCK:
        _HISTORY_CHECKS[key] = entry
        _HISTORY_CHECKS.move_to_end(key)
        while len(_HISTORY_CHECKS) > _HISTORY_CACHE_SIZE:
            _HISTORY_CHECKS.popitem(last=False)
    return result


def verification_premises(snapshot, plan, task_type, bindings, context, history):
    return freeze(
        {
            "configuration": snapshot.fingerprint,
            "plan": fingerprint(plan_data(plan)),
            "task_type": task_type,
            "bindings": freeze(bindings),
            "context": freeze(context),
            "history": fingerprint(freeze(tuple(event_data(event) for event in history))),
            "language": LANGUAGE_VERSION,
            "backend": BACKEND_VERSION,
            "compiler": COMPILER_VERSION,
        }
    )


def generate_plan(
    snapshot: ConfigurationSnapshot,
    plan: PlanDefinition,
    task_type: str,
    bindings: object,
    context: object = None,
    history: tuple[CallEvent, ...] = (),
    *,
    expansion_limit: int = 4096,
    compilation_cache=None,
    universal_inputs: bool = False,
    summary_reads=None,
    summary_writes=None,
    summary_outcomes=None,
    summary_effects=None,
    finish_rules=None,
    lemmas=None,
    fold_history: bool = True,
    encoding: str = "graph",
) -> VerificationProgram:
    """Generate a proof for exact task inputs/history and every enabled plan path.

    Tool postconditions are explicit assumptions checked at runtime. Failures
    retain their attempted-call prefix and check safety before halting the model.
    Off-plan actions are outside this static proof and remain runtime mediated.

    ``summary_effects`` maps a certified sub-plan's decision ID to its
    ``SummaryEffect``; its calls are then appended to this plan's trace as
    segments. ``finish_rules`` is for certifying a sub-plan: the finish rules,
    other than prefix-closed ones, to try at accepting exits, each in a branch of
    its own. The plan's effect clause is asserted there as well. ``lemmas`` is the
    trusted verifier's ``LemmaLibrary``; with it, the append lemmas a segmented
    program needs are proved once and stated without proof afterwards.
    """
    if type(expansion_limit) is not int or expansion_limit < 1:
        raise ValueError("Expansion limit must be a positive integer")
    if encoding not in ENCODINGS:
        raise ValueError(f"Unknown plan encoding: {encoding}")
    bindings, context, history = (
        freeze(bindings),
        freeze({} if context is None else context),
        tuple(history),
    )
    if not universal_inputs and not conforms(bindings, plan.parameters):
        raise TranslationError(
            "Plan bindings do not match its declared parameters: "
            + (mismatch(bindings, plan.parameters) or "the binding record is malformed")
        )
    try:
        if (
            compilation_cache is not None
            and compilation_cache.snapshot.fingerprint != snapshot.fingerprint
        ):
            raise TranslationError("Compilation cache uses a different configuration")
        compiled = (
            compilation_cache.compile(plan)
            if compilation_cache is not None
            else compile_plan(
                plan,
                {tool.id: tool for tool in snapshot.tools},
                {item.id: item for item in snapshot.plans},
            )
        )
        builder = _PlanEncoder(
            snapshot,
            compiled.plan,
            task_type,
            bindings,
            context,
            history,
            expansion_limit,
            compiled.argument_snapshots,
            universal_inputs=universal_inputs,
            summary_reads=summary_reads,
            summary_writes=summary_writes,
            summary_outcomes=summary_outcomes,
            summary_effects=summary_effects,
            finish_rules=finish_rules,
            lemmas=lemmas,
            fold_history=fold_history,
            encoding=encoding,
        )
        builder.premises = verification_premises(
            snapshot, plan, task_type, bindings, context, history
        )
        if universal_inputs:
            builder.premises = freeze(
                {**dict(builder.premises), "verification_scope": "universal_contract"}
            )
        program = builder.generate()
        return replace(
            program,
            source_map=freeze(
                {
                    **dict(compiled.source_map),
                    "assertions": builder.assertion_map,
                    "history_assertions": builder.history_assertion_map,
                }
            ),
        )
    except CompilationError as exc:
        raise TranslationError(str(exc)) from exc
    except RecursionError as exc:
        raise TranslationError(
            "Translation nesting limit exceeded; no partial program is verified"
        ) from exc


class _PlanEncoder:
    def __init__(
        self,
        snapshot,
        plan,
        task_type,
        bindings,
        context,
        history,
        limit,
        argument_snapshots=(),
        *,
        universal_inputs=False,
        summary_reads=None,
        summary_writes=None,
        summary_outcomes=None,
        summary_effects=None,
        finish_rules=None,
        lemmas=None,
        fold_history=True,
        encoding="graph",
    ):
        self.encoding = encoding
        self.lemmas = lemmas
        self.snapshot, self.plan, self.task_type = snapshot, plan, task_type
        self.tools = {tool.id: tool for tool in snapshot.tools}
        self.analysis = validate_plan(plan, self.tools)
        self.schema = dict(self.analysis.schema)
        self.states = {state.id: state for state in plan.states}
        self.policies = snapshot.applicable_policies(task_type)
        self.policy_reads = PolicyChecker(snapshot, task_type, context).dependencies
        # Certification only: finish rules to try, and the effect clause to prove.
        self.finish_rules = None if finish_rules is None else tuple(finish_rules)
        self.effect = (
            trace_clause(plan.contract.effect)
            if finish_rules is not None and plan.contract.has_effect
            else None
        )
        # Decision ID -> SummaryEffect for the certified sub-plans this plan invokes.
        self.summary_effects = {
            transition.action.specification.id: summary_effects[
                transition.action.specification.id
            ]
            for state in plan.states
            for transition in state.transitions
            if isinstance(transition.action, Decide)
            and transition.action.specification.id in (summary_effects or {})
        }
        # Logs some formula of this proof reads. A sub-plan's rows in any other
        # log cannot affect an assertion, so they are not modeled.
        read = set().union(
            *self.policy_reads.values(),
            *(log_reads(item.effect) for item in self.summary_effects.values()),
            log_reads(self.effect) if self.effect is not None else (),
        )
        self.segment_logs = {
            key
            for effect in self.summary_effects.values()
            for frame in (effect.accept, effect.halt, effect.failure)
            for key in frame or ()
            if key in read or (key[0], "*") in read
        }
        # With segments, formulas over the grown logs need named predicates.
        self.encoder = ExpressionEncoder(named_predicates=bool(self.segment_logs))
        self.segment_count = 0
        self.append_sites = {}
        # Exact inputs are constants of this proof. A local of the same name would
        # shadow the input, so such a name is left symbolic.
        inputs = (
            {
                name: (bindings[name], typ)
                for name, typ in plan.parameters.fields
                if name not in dict(plan.variables.fields)
            }
            if fold_history and not universal_inputs
            else {}
        )
        self.trace = TraceEncoder(
            self.encoder,
            self.tools,
            snapshot.task(task_type).context,
            context,
            history,
            fold_history=fold_history,
            inputs=inputs,
            # Only logs a modeled path can append to are variables; the rest are
            # constants of this proof.
            appended={
                (log, transition.action.tool)
                for state in plan.states
                for transition in state.transitions
                if isinstance(transition.action, Call)
                for log in ("attempts", "results")
            }
            | self.segment_logs,
        )
        # Rule conjunct (by identity) -> (variable, log, rule). The conjunct is
        # ``all(P(c) for c in log)``, and a certificate settles ``P(c)`` for the
        # sub-plan's rows (``settled_by_certificate``). The ghost variable holds
        # how many leading rows of the log are settled on the current path.
        self.settling = {}
        if self.segment_logs:
            self.trace.before_append = self.append_lemmas
            for policy in self.policies:
                for spec in policy.specifications:
                    if (
                        _closed(spec.formula)
                        and _lifts(spec.formula)
                        and not spec.argument_sources
                        # Checked at every terminal, and recorded rows are settled.
                        and CheckPhase.FINISH in spec.phases
                        and CheckPhase.AFTER_CALL in spec.phases
                        and all(tool != "*" for _, tool in self.policy_reads[spec.id])
                    ):
                        for node in _settles(spec.formula):
                            key = node.source.record.name, node.source.name
                            if key in self.trace.variables:
                                name = f"settled{len(self.settling)}"
                                self.settling[id(node)] = name, key, spec
        self.input_constants = {
            Variable(name): Literal(value, typ) for name, (value, typ) in inputs.items()
        }
        self.premises = verification_premises(snapshot, plan, task_type, bindings, context, history)
        self.bindings = bindings
        self.context, self.history = context, history
        self.limit, self.expansions, self.counter = limit, 0, 0
        self.assertions = 0
        self.lines: list[str] = []
        self.location = plan.entry
        self.assertion_states = []
        self.history_assertions = []
        self.indent = 1
        self.obligations: dict[tuple[str, str, str], Obligation] = {}
        self.assumptions: dict[tuple[str, str], Assumption] = {}
        self.names = {
            name: self.encoder.field("plan_args", plan.parameters, name)
            for name, _ in plan.parameters.fields
        }
        self.names.update({name: f"local{i}" for i, (name, _) in enumerate(plan.variables.fields)})
        self.availability = {
            name: f"available{i}" for i, (name, _) in enumerate(plan.variables.fields)
        }
        self.dependencies = {
            name: f"dependencies{i}" for i, (name, _) in enumerate(plan.variables.fields)
        }
        self.observations = {}
        self.argument_snapshots = frozenset(argument_snapshots)
        self.universal_inputs = universal_inputs
        self.summary_reads = summary_reads or {}
        self.summary_writes = summary_writes or {}
        # Decision ID -> (may halt, may fail) for certified sub-plan contracts.
        self.summary_outcomes = summary_outcomes or {}
        self.policy_encodings = {}
        self.rules = {
            spec.id: spec for policy in self.policies for spec in policy.specifications
        }
        self.skip_reasons = {}
        # A certified sub-plan whose calls are not in this trace (the D6 baseline)
        # may call any tool, so no rule is known to be out of this plan's reach.
        self.hidden_calls = any(
            isinstance(transition.action, Decide)
            and transition.action.specification.id not in self.summary_effects
            and any(
                transition.action.specification.id in known
                for known in (self.summary_reads, self.summary_writes, self.summary_outcomes)
            )
            for state in plan.states
            for transition in state.transitions
        )
        self.lineage_specs = tuple(
            spec
            for policy in self.policies
            for spec in policy.specifications
            if spec.argument_sources
        )
        self.lineage = LineageEncoder(self) if self.lineage_specs else None
        self.origin_checks = {spec.id: f"origin_ok{i}" for i, spec in enumerate(self.lineage_specs)}
        self.unsupported_lineage = set()
        for policy in self.policies:
            if not policy.specifications:
                self.obligation(
                    "policy", policy.id, unsupported="Policy has no formal specification"
                )
            for spec in policy.specifications:
                for placement in self.placements(spec):
                    self.obligation("policy", spec.id, placement)
        self.initial_index = len(history)
        # Plan variables any expression reads; other results are never inspected.
        self.referenced = frozenset().union(
            *(dependencies(expr) for expr in plan_expressions(plan))
        )
        self.deferred_assumptions = []
        self.policy_texts = []
        # Fields some formula of this proof reads element by element: the plan's
        # expressions and contract, the rules, and the preconditions it must prove.
        # A tool postcondition is assumed without its facts about other sequences.
        self.element_reads = frozenset().union(
            *(element_reads(expr) for expr in plan_expressions(plan)),
            *(element_reads(spec.formula) for spec in self.rules.values()),
            *(
                element_reads(contract.requires)
                for state in plan.states
                for transition in state.transitions
                for contract in (
                    (self.tools[transition.action.tool].contract,)
                    if isinstance(transition.action, Call)
                    else (transition.action.specification.contract,)
                    if isinstance(transition.action, Decide)
                    else ()
                )
            ),
            *(element_reads(item.effect) for item in self.summary_effects.values()),
        )
        self.postconditions = {}
        # (state, tool) of the calls on the way to the current state, for
        # diagnostics; None after a join of paths with different calls.
        self.path_calls = []
        # Every call of the plan, in plan order: what is left to name then.
        self.plan_calls = [
            (state.id, transition.action.tool)
            for state in plan.states
            for transition in state.transitions
            if isinstance(transition.action, Call)
        ]
        self.settled_instances = {}

    def placements(self, spec):
        """``policy_placements``, without the finish rules a certificate does not try."""
        placements = policy_placements(spec)
        if (
            self.finish_rules is not None
            and spec.id not in self.finish_rules
            and not _closed(spec.formula)
        ):
            placements = tuple(item for item in placements if item != TERMINAL)
        return placements

    def append_lemmas(self, key, variable, rows):
        """A placeholder for the lemma calls due before ``variable`` grows by ``rows``.

        Which predicates range over this log is known only once every assertion
        is encoded, so ``generate`` fills the line in.
        """
        marker = f"{_APPEND}{len(self.append_sites)}"
        self.append_sites[marker] = self.trace.row_types[key], variable, rows
        return (marker,)

    def obligation(self, kind, subject, phase="", unsupported=""):
        key = kind, subject, phase
        if key not in self.obligations:
            self.obligations[key] = Obligation(
                f"o{len(self.obligations)}", kind, subject, phase, unsupported=unsupported
            )
        elif unsupported:
            self.obligations[key] = replace(self.obligations[key], unsupported=unsupported)
        return key

    def line(self, text):
        self.lines.append("  " * self.indent + text)

    def assertion(self, text, key):
        self.assertions += 1
        if self.assertions % SPLIT_EVERY == 0:
            self.line(_SPLIT)  # Resolved in ``generate``, once the size is known.
        self.line(f"assert {text};")
        self.assertion_states.append((len(self.lines), self.location))
        item = self.obligations[key]
        self.obligations[key] = replace(item, lines=item.lines + (len(self.lines),))

    def expression(self, expr, schema, names, key, lengths=None):
        encoded = self.encoder.encode(
            expr,
            schema,
            names,
            sequence_lengths=lengths,
            availability=self.availability if names is self.names else None,
            constants=self.trace.constants
            if names is self.trace.names
            else self.input_constants
            if names is self.names
            else None,
            symbols=self.trace.symbols if names is self.trace.names else None,
        )
        self.assertion(encoded.defined, key)
        if encoded.available != "true":
            self.assertion(encoded.available, self.obligation("freshness", key[1], key[2]))
        return encoded.text

    def condition(self, expr, schema, names, key, lengths=None):
        self.assertion(self.expression(expr, schema, names, key, lengths), key)

    def policies_at(self, phase):
        """Call-boundary checks, only for formulas that are not prefix-closed."""
        if self.has_boundary_checks(phase):
            self._assert_policies(phase.value)

    def terminal_policies(self, *, closed_only=False):
        """Assert formulas over the complete trace of an accepting or halting path.

        ``closed_only`` limits the check to prefix-closed formulas, which hold at any
        point of a conforming execution; finish-only formulas wait for a terminal.
        """
        self._assert_policies(TERMINAL, closed_only=closed_only)

    def settled(self, spec):
        """Instances of ``spec`` over recorded rows that the history already decides.

        For a past-local ``all(P(c) for c in log)``, an instance whose row ``c`` is
        recorded has the value the monitor computed at that call's boundary, since
        later rows cannot change it. A satisfied check needs no re-derivation; a
        failed one already fails this proof through its history obligation. That
        requires the formula to be checked after calls return: only then does the
        check of call ``k`` see every row with an index up to ``k``, including the
        result row that shares its attempt's index.
        """
        if not self.history or CheckPhase.AFTER_CALL not in spec.phases:
            return {}
        cached = self.settled_instances.get(spec.id)
        if cached is None:
            cached = {}
            for node in decided_by_history(spec.formula):
                log, tool = node.source.record.name, node.source.name
                recorded = self.trace.recorded(log, tool)
                if recorded:
                    cached[id(node)] = recorded
            self.settled_instances[spec.id] = cached
        return cached

    def settled_rows(self, spec):
        """``skip`` for encoding ``spec`` on the current path, and what it depends on.

        Next to the recorded rows the history settles, a certified sub-plan's exit
        settles the rows up to its segment (``exit_segments``). Where nothing was
        appended to the log since, every instance is settled.
        """
        skip = self.settled(spec)
        if not self.settling:
            return skip, ()
        skip, marks = dict(skip), []
        for identifier, (variable, key, owner) in self.settling.items():
            if owner is spec:
                mark = self.trace.marks.get(identifier)
                tail = self.trace.tails.get(key)
                marks.append((mark, tail))
                if mark is not None and mark[0] == self.trace.versions[key]:
                    skip[identifier] = SETTLED
                elif (
                    self.trace.counts[key] is None
                    and mark is not None
                    and tail is not None
                    and tail[0] == mark[0]
                ):
                    # The log's length is unknown, but the rows appended since the
                    # conjunct was settled are known one by one.
                    skip[identifier] = Tail(variable, tail[1])
                elif mark is not None and mark[1] is not None:
                    skip[identifier] = mark[1], variable
                else:
                    skip[identifier] = skip.get(identifier, 0), variable
        return skip, tuple(marks)

    def unaffected(self, spec):
        """Why no modeled path can change the value of ``spec``, or ``""`` (design D23).

        The plan's appends are its own calls, the calls of the sub-plans compiled
        into it, and the frames of the certified sub-plans it invokes; together
        they are the trace's variables. Two cases:

        - the plan appends to no log the rule reads, so the rule has the value the
          recorded trace gives it;
        - every top-level conjunct is ``all(P(c) for c in log)`` over a log the
          plan does not append to, and the recorded rows of that log are decided
          by the monitor (``settled``). No new instance can arise.

        A rule that needs a call the plan never makes as *evidence* is in neither
        case: the plan appends to the log the rule constrains.
        """
        reason = self.skip_reasons.get(spec.id)
        if reason is None:
            reason = self.skip_reasons[spec.id] = self._unaffected(spec)
        return reason

    def _unaffected(self, spec):
        if spec.argument_sources or self.hidden_calls:
            return ""
        appended = self.trace.variables
        if not any(
            key in appended or key[1] == "*" and any(log == key[0] for log, _ in appended)
            for key in self.policy_reads[spec.id]
        ):
            return UNREAD
        settled = self.settled(spec)
        for part in conjuncts(spec.formula):
            if not (
                isinstance(part, Quantifier)
                and part.kind == QuantifierKind.ALL
                and isinstance(part.source, Field)
                and isinstance(part.source.record, Variable)
                and part.source.record.name in ("attempts", "results")
            ):
                return ""
            key = part.source.record.name, part.source.name
            if key in appended:
                return ""
            recorded = self.trace.recorded(*key)
            if recorded and settled.get(id(part)) != recorded:
                return ""
        return UNCONSTRAINED

    def floors(self):
        """Rows each log of unknown length has on every path here (design D24).

        Not used with sub-plan segments: the rows before a segment are handled by
        settled rows and named predicates there.
        """
        return None if self.segment_logs else self.trace.sequence_floors

    def has_boundary_checks(self, phase):
        return any(
            phase.value in self.placements(spec)
            for policy in self.policies
            for spec in policy.specifications
        )

    def _assert_policies(self, placement, *, closed_only=False, only=None):
        lengths = None
        # Calls made so far; unknown where joined paths made different numbers.
        index = self.trace.index_value
        calls = None if index is None else index - self.initial_index
        for policy in self.policies:
            for spec in policy.specifications:
                if placement not in self.placements(spec):
                    continue
                if closed_only and not _closed(spec.formula):
                    continue
                if only is not None and spec.id != only:
                    continue
                guard = None
                if placement == TERMINAL and CheckPhase.FINISH not in spec.phases:
                    # The monitor checks this formula only at call boundaries, so a
                    # path without calls never checks it.
                    if calls == 0:
                        continue
                    if calls is None:
                        guard = f"{self.trace.index} != {self.initial_index}"
                # A formula's encoding depends only on the logs it reads and on
                # which of their rows are settled. Reuse it while those are
                # unchanged, e.g. at sibling terminals.
                skip, marks = self.settled_rows(spec)
                cached = (spec.id, self.trace.version(self.policy_reads[spec.id]), marks)
                encoded = self.policy_encodings.get(cached)
                if encoded is None:
                    if lengths is None:
                        lengths = self.trace.sequence_lengths
                    encoded = self.encoder.encode(
                        spec.formula,
                        self.trace.schema,
                        self.trace.names,
                        sequence_lengths=lengths,
                        constants=self.trace.constants,
                        symbols=self.trace.symbols,
                        skip=skip,
                        floors=self.floors(),
                    )
                    self.policy_encodings[cached] = encoded

                def check(text, key, guard=guard):
                    self.policy_texts.append(text)
                    self.assertion(text if guard is None else f"({guard}) ==> ({text})", key)

                key = self.obligation("policy", spec.id, placement)
                if (
                    encoded.text == "true"
                    and encoded.defined == "true"
                    and encoded.available == "true"
                    and spec.id not in self.origin_checks
                    and self.unaffected(spec)
                ):
                    # Nothing to assert: the rule holds here, and no modeled path
                    # can change that. Only an assertion already reduced to
                    # ``true`` is dropped, so the test above decides the report's
                    # wording, never the verdict.
                    continue
                # Report a terminal failure at the last call on this path that the
                # formula constrains, which is where a repair belongs.
                location = self.location
                if placement == TERMINAL:
                    triggers = _triggers(spec.formula)
                    # After a join the calls on the way here are not known; the
                    # plan's own calls that the formula constrains still are.
                    calls = self.plan_calls if self.path_calls is None else self.path_calls
                    sites = [state for state, tool in calls if tool in triggers]
                    if sites:
                        self.location = sites[-1]
                check(encoded.defined, key)
                if encoded.available != "true":
                    check(encoded.available, self.obligation("freshness", spec.id, placement))
                check(encoded.text, key)
                if spec.id in self.origin_checks:
                    check(self.origin_checks[spec.id], key)
                self.location = location

    def generate(self):
        e, plan = self.encoder, self.plan
        if not self.universal_inputs:
            self.line(
                f"var plan_args: {e.type_name(plan.parameters)} := {e.value(self.bindings, plan.parameters)};"
            )
        for name, typ in plan.variables.fields:
            # Structural definite assignment ensures defaults cannot supply evidence.
            self.line(f"var {self.names[name]}: {e.type_name(typ)} := {e.default(typ)};")
            self.line(f"var {self.availability[name]}: bool := false;")
            self.line(f"var {self.dependencies[name]}: set<int> := {{}};")
            if self.lineage:
                self.line(f"var {self.lineage.names[name]}: ValueLineage := NoLineage;")
        for spec in self.lineage_specs:
            historical = check_argument_sources(spec, self.tools, self.history)
            if historical.status not in (CheckStatus.SATISFIED, CheckStatus.VIOLATED):
                for placement in self.placements(spec):
                    self.obligation("policy", spec.id, placement, unsupported=historical.message)
            value = "true" if historical.status == CheckStatus.SATISFIED else "false"
            self.line(f"var {self.origin_checks[spec.id]}: bool := {value};")
        for line in self.trace.initialization:
            self.line(line)
        for variable, key, _ in self.settling.values():
            # Recorded rows are settled by the history, as in ``settled``.
            self.line(f"var {variable}: int := {self.trace.recorded(*key)};")
        self.check_history()
        if self.universal_inputs:
            self.assertion("true", self.obligation("contract_domain", plan.id))
            pre = e.encode(plan.contract.requires, {"args": plan.parameters}, {"args": "plan_args"})
            self.line(f"assume {{:axiom}} ({pre.defined}) && ({pre.text});")
            self.assumptions["domain", plan.id] = Assumption(
                "contract_domain", plan.id, "Every typed input satisfying the declared precondition"
            )
        else:
            self.condition(
                plan.contract.requires,
                {"args": plan.parameters},
                {"args": "plan_args"},
                self.obligation("plan_precondition", plan.id),
            )
        self.graph()
        # A tool postcondition is assumed only where an assertion can use it: its
        # result is referenced by a plan expression, or a policy assertion reads
        # the tool's results log. Omitting an assumption only weakens hypotheses,
        # and unused nested quantifiers can stall the solver.
        logs = set(re.findall(r"\bt[ar]\d+\b", "\n".join(self.policy_texts)))
        for position, assumption, log in self.deferred_assumptions:
            if log in logs:
                self.lines[position] = assumption
        if self.append_sites:
            if self.lemmas is not None:
                self.lemmas.prepare(e, "\n".join(self.lines))
            named = e.named_predicates("\n".join(self.lines))
            if any(item.key in e.proved_lemmas for item in named):
                self.assumptions["lemmas", plan.id] = Assumption(
                    "lemma_library",
                    plan.id,
                    "Append lemmas stated without proof were proved by this verifier in an "
                    "earlier run of the same definitions",
                )
            # Before a log grows, state for each predicate over it that it stays true.
            for position, line in enumerate(self.lines):
                site = self.append_sites.get(line.strip())
                if site is not None:
                    element, variable, rows = site
                    calls = [
                        f"{item.name}Grows({variable}, {rows});"
                        for item in named
                        if item.element == element
                    ]
                    self.lines[position] = line.replace(
                        line.strip(), " ".join(calls) or "// no predicate ranges over this log"
                    )
        # A split point makes the verifier check what follows as a separate part,
        # with everything asserted before it assumed, as within one part.
        split = self.assertions > SPLIT_ABOVE
        self.lines = [
            (line.replace(_SPLIT, "assert {:split_here} true;") if split else "")
            if line.strip() == _SPLIT
            else line
            for line in self.lines
        ]
        # Register the parameter type before rendering the declarations.
        parameters = e.type_name(plan.parameters)
        body = "\n".join(self.lines)
        used = body + (f" {parameters}" if self.universal_inputs else "")
        skipped = {
            key: self.unaffected(self.rules[key[1]])
            for key, item in self.obligations.items()
            if key[0] == "policy" and key[1] in self.rules and not item.lines and not item.unsupported
        }
        notes = "".join(
            f"// skipped {subject}: {reason}\n"
            for subject, reason in dict.fromkeys(
                (key[1], reason) for key, reason in skipped.items() if reason
            )
        )
        header = (
            e.declarations_for(used)
            + (LINEAGE_DECLARATIONS if self.lineage else "")
            + f"\n\n// {'Shared graph' if self.shared_blocks else 'Bounded paths'}: {self.expansions} states; limit: {self.limit}.\n"
            + notes
            + (
                f"ghost method VerifyPlan(plan_args: {parameters}) {{\n"
                if self.universal_inputs
                else "ghost method VerifyPlan() {\n"
            )
        )
        offset = header.count("\n")
        self.assertion_map = freeze(
            {str(line + offset): state for line, state in self.assertion_states}
        )
        self.history_assertion_map = freeze(
            {str(line + offset): source for line, source in self.history_assertions}
        )
        obligations = tuple(
            replace(
                item,
                lines=tuple(line + offset for line in item.lines),
                skipped=skipped.get(key, ""),
            )
            for key, item in self.obligations.items()
        )
        terminal_only = any(
            _closed(spec.formula) for policy in self.policies for spec in policy.specifications
        )
        assumptions = (
            tuple(self.assumptions.values())
            + (
                (
                    Assumption(
                        "contract_satisfiability",
                        plan.id,
                        "Prefix-closed policies are checked at terminal states only. A failed "
                        "call is covered by the successful branch, which assumes that a result "
                        "satisfying the postcondition exists whenever the precondition holds",
                    ),
                )
                if terminal_only
                else ()
            )
            + (
                Assumption(
                    "execution",
                    plan.id,
                    "Static paths use AUTO on-plan calls; deviations are monitored at runtime",
                ),
                Assumption(
                    "termination",
                    plan.id,
                    "External tools may fail or not return; this is not a total-correctness proof",
                ),
            )
        )
        return VerificationProgram(
            header + "\n".join(self.lines) + "\n}\n",
            obligations,
            assumptions,
            self.premises,
            symbols=(
                "VerifyPlan",
                *e.helper_symbols_for(used),
                *(("HasOrigin",) if self.lineage else ()),
            ),
        )

    def graph(self):
        """Emit every state exactly once, merging symbolic state at joins.

        This is the paper's encoding (§2.2, A.3): the state after a join is the
        disjunction of its incoming states. A state with one incoming edge is
        nested in its predecessor's branch; a join is a shared block selected by
        ``control``, where Dafny's branch join retains the guarded incoming values,
        trace and availability. Generation-time facts that hold on every incoming
        edge (log lengths, appended rows' positions, indices and literal arguments)
        are kept, so formulas over them still fold; differing facts stay symbolic.
        """
        incoming = Counter(edge.target for state in self.plan.states for edge in state.transitions)
        if self.encoding == "paths":
            # Measurement baseline only: duplicates every suffix below a join.
            self.blocks = {self.plan.entry}
        else:
            self.blocks = {self.plan.entry} | {
                state for state, count in incoming.items() if count > 1
            }
        self.shared_blocks = len(self.blocks) > 1
        if not self.shared_blocks:
            self.state(self.states[self.plan.entry])
            return
        order = [state for state in self.analysis.order if state in self.blocks]
        self.state_numbers = {state: index for index, state in enumerate(order)}
        self.incoming = {state: [] for state in order}
        self.incoming[self.plan.entry].append(self.facts())
        self.line(f"var control: int := {self.state_numbers[self.plan.entry]};")
        for state_id in order:
            incoming = self.incoming[state_id]
            self.trace.join([facts[0] for facts in incoming])
            # Diagnostics name the calls on the way here only if every path agrees.
            calls = {facts[1] for facts in incoming}
            known = len(calls) == 1 and None not in calls
            self.path_calls = list(calls.pop()) if known else None
            self.unsupported_lineage = set().union(*(facts[2] for facts in incoming))
            self.line(f"if control == {self.state_numbers[state_id]} {{")
            self.indent += 1
            self.state(self.states[state_id])
            self.indent -= 1
            self.line("}")

    def facts(self):
        """Generation-time facts at this point, for a shared block's incoming edge."""
        calls = None if self.path_calls is None else tuple(self.path_calls)
        return self.trace.snapshot(), calls, self.unsupported_lineage.copy()

    def check_history(self):
        """Preserve past prefix breaches even when the new plan has no future calls."""

        def record(event, checks, kind, phase):
            for check in checks:
                if not check.required_now:
                    continue
                supported = check.status in (CheckStatus.SATISFIED, CheckStatus.VIOLATED)
                key = self.obligation(
                    kind,
                    check.id,
                    phase,
                    unsupported="" if supported else check.message or check.status.value,
                )
                if check.status == CheckStatus.SATISFIED:
                    # Decided on the recorded trace; an `assert true` adds nothing.
                    continue
                if supported:
                    self.assertion("false", key)
                    self.assertion_states.pop()  # A past event has no location in this candidate.
                    self.history_assertions.append(
                        (
                            len(self.lines),
                            {
                                "index": event.index,
                                "call": event.request.id,
                                "phase": phase.split(":", 1)[1],
                                "kind": kind,
                                "subject": check.id,
                            },
                        )
                    )

        checks = history_checks(self.snapshot, self.task_type, self.context, self.history)
        for event, records in zip(self.history, checks, strict=True):
            for kind, phase, results in records:
                record(event, results, kind, phase)

    def state(self, state: State):
        previous, self.location = self.location, state.id
        try:
            self._state(state)
        finally:
            self.location = previous

    def _state(self, state: State):
        self.expansions += 1
        if self.expansions > self.limit:
            raise TranslationError("Plan expansion limit exceeded; no partial program is verified")
        if state.terminal is not None:
            if state.terminal == Terminal.ERROR:
                self.assertion("false", self.obligation("plan_integrity", state.id))
            if state.terminal == Terminal.ACCEPT:
                key = self.obligation("plan_postcondition", self.plan.id)
                output = self.expression(state.output, self.schema, self.names, key)
                self.condition(
                    self.plan.contract.ensures,
                    {"args": self.plan.parameters, "result": self.plan.result},
                    {"args": "plan_args", "result": output},
                    key,
                )
                if self.effect is not None:
                    self.effect_clause(output)
                if self.finish_rules is None:
                    self.terminal_policies()
                else:
                    # A certificate must prove the prefix-closed rules. Every other
                    # finish rule is tried in a branch of its own, so a rule that
                    # fails is not assumed while the next one is checked.
                    self.terminal_policies(closed_only=True)
                    for identifier in self.finish_rules:
                        self.line("if * {")
                        self.indent += 1
                        self._assert_policies(TERMINAL, only=identifier)
                        self.line("return;")
                        self.indent -= 1
                        self.line("}")
            elif state.terminal == Terminal.HALT:
                # A halt refuses to proceed, so completion (finish) formulas do not
                # apply; the calls made on the way must still conform.
                self.terminal_policies(closed_only=True)
            self.line("return;")
            return
        if state.mode == ChoiceMode.ORDERED:
            self.ordered(state, 0)
            return
        guards = [self.guard(state, item) for item in state.transitions]
        self.assertion(
            " || ".join(f"({guard})" for guard in guards), self.obligation("nonblocking", state.id)
        )
        self.line("if {")
        self.indent += 1
        for transition, guard in zip(state.transitions, guards, strict=True):
            self.line(f"case ({guard}) =>")
            self.indent += 1
            self.transition(transition)
            self.indent -= 1
        self.indent -= 1
        self.line("}")

    def effect_clause(self, output):
        """Assert this plan's effect clause at an accepting exit of its certificate.

        Certification starts from an empty trace, so the rows the plan added are
        the whole trace.
        """
        key = self.obligation("plan_effect", self.plan.id)
        encoded = self.encoder.encode(
            self.effect,
            {**self.trace.schema, "args": self.plan.parameters, "result": self.plan.result},
            {"args": "plan_args", "result": output},
            sequence_lengths=self.trace.sequence_lengths,
            constants=self.trace.constants,
            symbols=self.trace.symbols,
            floors=self.floors(),
        )
        # Its text decides which tool postconditions are assumed, as for policies.
        self.policy_texts.append(encoded.text)
        self.assertion(encoded.defined, key)
        self.assertion(encoded.text, key)

    def guard(self, state, transition):
        return self.expression(
            transition.guard,
            self.schema,
            self.names,
            self.obligation("guard", transition.id, state.id),
        )

    def ordered(self, state, index):
        if index == len(state.transitions):
            self.assertion("false", self.obligation("nonblocking", state.id))
            self.line("return;")
            return
        transition = state.transitions[index]
        guard = self.guard(state, transition)
        self.line(f"if ({guard}) {{")
        self.indent += 1
        self.transition(transition)
        self.indent -= 1
        self.line("} else {")
        self.indent += 1
        self.ordered(state, index + 1)
        self.indent -= 1
        self.line("}")

    def transition(self, transition: Transition):
        trace = self.trace.snapshot()
        unsupported = self.unsupported_lineage.copy()
        calls = None if self.path_calls is None else list(self.path_calls)
        try:
            self._transition(transition)
        finally:
            self.trace.restore(trace)
            self.path_calls = calls
            self.unsupported_lineage = unsupported

    def _transition(self, transition: Transition):
        if isinstance(transition.action, Decide):
            self.decide(transition)
        elif transition.action is not None:
            self.call(transition)
        for update in transition.updates:
            text = self.expression(
                update.value, self.schema, self.names, self.obligation("update", transition.id)
            )
            sources = "{}" if update.name in self.argument_snapshots else self.sources(update.value)
            if self.lineage:
                lineage = self.lineage.expression(update.value)
                if self.lineage.supported(update.value, self.unsupported_lineage):
                    self.unsupported_lineage.discard(update.name)
                else:
                    self.unsupported_lineage.add(update.name)
                self.line(f"{self.lineage.names[update.name]} := {lineage};")
            self.line(
                f"{self.names[update.name]}, {self.dependencies[update.name]}, {self.availability[update.name]} := {text}, {sources}, true;"
            )
        if transition.action is not None and not isinstance(transition.action, Decide):
            self.invalidate(self.tools[transition.action.tool].effects.writes, self.counter)
        if transition.target in self.blocks and self.shared_blocks:
            self.line(f"control := {self.state_numbers[transition.target]};")
            self.incoming[transition.target].append(self.facts())
        else:
            self.state(self.states[transition.target])

    def sources(self, expr):
        return (
            " + ".join(
                self.dependencies[name]
                for name in sorted(dependencies(expr))
                if name in self.dependencies
            )
            or "{}"
        )

    def invalidate(self, writes, current=None):
        """Make observations stale whose reads intersect ``writes``.

        ``current`` is a tool call's own observation, made after its write.
        """
        stale = [
            str(index)
            for index, reads in self.observations.items()
            if index != current and intersects(writes, reads)
        ]
        if not stale:
            return
        invalidated = "{" + ", ".join(stale) + "}"
        for name in self.dependencies:
            self.line(f"if {self.dependencies[name]} * {invalidated} != {{}} {{")
            self.indent += 1
            self.line(f"{self.availability[name]}, {self.dependencies[name]} := false, {{}};")
            self.indent -= 1
            self.line("}")

    def call(self, transition):
        action = transition.action
        tool = self.tools[action.tool]
        self.counter += 1
        self.observations[self.counter] = tool.effects.reads
        if self.path_calls is not None:
            self.path_calls.append((self.location, tool.id))
        args, result = f"args{self.counter}", f"result{self.counter}"
        values = {
            binding.name: self.expression(
                binding.value, self.schema, self.names, self.obligation("arguments", transition.id)
            )
            for binding in action.arguments
        }
        self.line(f"var {args} := {self.encoder.construct(tool.parameters, values)};")
        schema, names = {"args": tool.parameters}, {"args": args}
        self.condition(
            tool.contract.requires,
            schema,
            names,
            self.obligation("tool_precondition", tool.id, transition.id),
        )
        self.capture_lineage(action)
        for line in self.trace.attempt(tool.id, args, action.arguments):
            self.line(line)
        self.policies_at(CheckPhase.BEFORE_CALL)
        if self.has_boundary_checks(CheckPhase.AFTER_CALL):
            # A failed call ends the modeled path after its attempt. Prefix-closed
            # formulas need no check here: this trace is a prefix of the successful
            # branch, which reaches a checked terminal (contract satisfiability).
            self.line("if * {")
            self.indent += 1
            self.policies_at(CheckPhase.AFTER_CALL)
            self.line("return;")
            self.indent -= 1
            self.line("}")
        self.line(f"var {result}: {self.encoder.type_name(tool.result)} :| true;")
        ensures = self.postconditions.get(tool.id)
        if ensures is None:
            ensures = self.postconditions[tool.id] = usable_postcondition(
                tool.contract.ensures, self.element_reads
            )
        post = self.encoder.encode(
            ensures, {**schema, "result": tool.result}, {**names, "result": result}
        )
        assumption = f"assume {{:axiom}} ({post.defined}) && ({post.text});"
        if action.bind is not None and action.bind in self.referenced:
            self.line(assumption)
        else:
            # Decided at the end: needed only if a policy assertion reads this log.
            self.line("// postcondition not needed by any assertion")
            self.deferred_assumptions.append(
                (
                    len(self.lines) - 1,
                    "  " * self.indent + assumption,
                    self.trace.variables.get(("results", tool.id)),
                )
            )
        self.assumptions["tool", tool.id] = Assumption(
            "tool_contract",
            tool.id,
            "Successful results have the declared type and satisfy their contract; checked after execution",
        )
        for line in self.trace.result(tool.id, args, result):
            self.line(line)
        self.policies_at(CheckPhase.AFTER_CALL)
        if action.bind is not None:
            self.line(f"{self.names[action.bind]} := {result};")
            self.line(
                f"{self.availability[action.bind]}, {self.dependencies[action.bind]} := true, {{{self.counter}}};"
            )
            if self.lineage:
                self.line(
                    f"{self.lineage.names[action.bind]} := {self.lineage.source(self.counter, tool.id)};"
                )
                self.unsupported_lineage.discard(action.bind)

    def capture_lineage(self, action):
        if not self.lineage:
            return
        expression = Record(tuple((binding.name, binding.value) for binding in action.arguments))
        lineage = self.lineage.expression(expression)
        for spec in self.lineage_specs:
            for requirement in spec.argument_sources:
                if requirement.tool != action.tool:
                    continue
                if not self.lineage.supported(
                    expression, self.unsupported_lineage, requirement.argument_path
                ):
                    for placement in self.placements(spec):
                        self.obligation(
                            "policy",
                            spec.id,
                            placement,
                            unsupported="Dynamic-index, constructed-sequence, or quantified lineage is unsupported",
                        )
                name = self.origin_checks[spec.id]
                self.line(
                    f"{name} := {name} && ({self.lineage.requirement(lineage, requirement)});"
                )

    def decide(self, transition):
        action = transition.action
        spec = action.specification
        self.counter += 1
        args, result = f"decision_args{self.counter}", f"decision_result{self.counter}"
        values = {
            binding.name: self.expression(
                binding.value,
                self.schema,
                self.names,
                self.obligation("decision_arguments", transition.id),
            )
            for binding in action.arguments
        }
        self.line(f"var {args} := {self.encoder.construct(spec.parameters, values)};")
        self.condition(
            spec.contract.requires,
            {"args": spec.parameters},
            {"args": args},
            self.obligation("decision_precondition", spec.id, transition.id),
        )
        effect = self.summary_effects.get(spec.id)
        may_halt, may_fail = self.summary_outcomes.get(spec.id, (False, False))
        if effect is not None:
            settle = self.check_boundary(effect)
            # A sub-plan halt halts this plan, and a failure inside it ends this
            # modeled path. Each exit adds its own rows; the calls made so far,
            # the sub-plan's included, must conform.
            for kind in ("halt", "failure"):
                if getattr(effect, kind) is None:
                    continue
                trace = self.trace.snapshot()
                calls = None if self.path_calls is None else list(self.path_calls)
                self.line("if * {")
                self.indent += 1
                self.exit_segments(effect, kind, spec, args, settle=settle)
                self.terminal_policies(closed_only=True)
                self.line("return;")
                self.indent -= 1
                self.line("}")
                self.trace.restore(trace)
                self.path_calls = calls
        elif may_halt or may_fail:
            # A sub-plan halt halts this plan; a failure inside it ends this modeled
            # path. Either way the calls made so far must conform. The successful
            # branch may be vacuous (the contract is not known to be satisfiable),
            # so the prefix is checked here rather than at a later terminal.
            self.line("if * {")
            self.indent += 1
            self.terminal_policies(closed_only=True)
            self.line("return;")
            self.indent -= 1
            self.line("}")
        self.line(f"var {result}: {self.encoder.type_name(spec.result)} :| true;")
        post = self.encoder.encode(
            spec.contract.ensures,
            {"args": spec.parameters, "result": spec.result},
            {"args": args, "result": result},
        )
        self.line(f"assume {{:axiom}} ({post.defined}) && ({post.text});")
        if effect is not None:
            self.exit_segments(effect, "accept", spec, args, result, settle)
        self.assumptions["decision", spec.id] = Assumption(
            "subplan_summary" if spec.id in self.summary_reads else "decision_contract",
            spec.id,
            "Opaque outputs have the declared type and checked postcondition; invalid bindings cannot advance execution. No derivation or termination guarantee is assumed",
        )
        if action.bind is not None:
            sources = (
                " + ".join(self.sources(binding.value) for binding in action.arguments) or "{}"
            )
            if spec.id in self.summary_reads:
                self.observations[self.counter] = self.summary_reads[spec.id]
                sources += f" + {{{self.counter}}}"
            self.line(
                f"{self.availability[action.bind]}, {self.dependencies[action.bind]} := true, {sources};"
            )
            self.line(f"{self.names[action.bind]} := {result};")
            if self.lineage:
                self.line(f"{self.lineage.names[action.bind]} := NoLineage;")
                self.unsupported_lineage.discard(action.bind)
        if spec.id in self.summary_writes:
            # The sub-plan's writes invalidate the caller's observations. Its own
            # result stays, like a tool call's: the certificate proves that the
            # body returns a value none of its writes made stale. A result that
            # depends on an argument the writes made stale goes with it.
            own = self.counter if self.counter in self.observations else None
            self.invalidate(self.summary_writes[spec.id], own)

    def check_boundary(self, effect):
        """Rule conjuncts an invocation settles, after checking this plan's rows so far.

        Returns the conjuncts of ``settling`` that read a log the sub-plan can
        append to. Their instances for the sub-plan's rows are decided by its
        certificate. The instances for the rows this plan appended before the call
        are asserted here, over the logs as they are now; being past-local, they
        cannot change afterwards. A prefix-closed rule that holds at the end of a
        path holds here too, so the assertion rejects no conforming plan.
        """
        touched = set().union(
            *(
                frame & self.segment_logs
                for frame in (effect.accept, effect.halt, effect.failure)
                if frame
            )
        )
        settle, checked = [], set()
        for identifier, (_, key, rule) in self.settling.items():
            if not self.policy_reads[rule.id] & touched:
                continue
            settle.append(identifier)
            mark = self.trace.marks.get(identifier)
            if mark is not None and mark[0] == self.trace.versions[key]:
                continue  # No row since an earlier invocation settled the log.
            settled = self.settled(rule).get(identifier, 0) if mark is None else mark[1]
            if self.trace.counts[key] is not None and self.trace.counts[key] == settled:
                continue  # This plan has appended no row to the log.
            if rule.id not in checked:
                checked.add(rule.id)
                self._assert_policies(TERMINAL, only=rule.id)
        return tuple(settle)

    def exit_segments(self, effect, kind, spec, args, result=None, settle=()):
        """Append what one exit of a certified sub-plan adds to this plan's trace.

        Each log in the exit's frame that some formula reads grows by a fresh
        segment of unknown rows, whose indices lie after the calls made so far.
        What the certificate proved for this exit is then used in one of two ways.

        A rule conjunct in ``settle`` is decided for the sub-plan's rows wherever
        they stand (``settled_by_certificate``). Those rows, and this plan's
        earlier ones (``check_boundary``), are marked as settled, and later
        assertions leave them out.

        Every other clause is assumed over the segments alone, with every other
        log empty: the remaining prefix-closed rules, at an accepting exit also
        the finish rules the certificate proved and the declared effect clause.
        Such a clause is never assumed over the logs after the call; whether the
        rule holds there is what the terminal assertions check.
        """
        frame = getattr(effect, kind)
        if not frame:
            return  # No call is made on the way to this exit.
        self.segment_count += 1
        index, clock = self.trace.index, f"clock{self.segment_count}"
        self.line(f"var {clock}: int :| true;")
        self.line(f"assume {{:axiom}} {clock} >= {index};")
        segments = {}
        for key in self.trace.variables:
            if key in frame and key in self.segment_logs:
                name = f"seg{self.segment_count}_{len(segments)}"
                row = self.trace.row_types[key]
                at = self.encoder.field(f"({name})[k]", row, "index")
                self.line(f"var {name}: seq<{self.encoder.type_name(row)}> :| true;")
                self.line(
                    f"assume {{:axiom}} forall k: int {{:trigger ({name})[k]}} :: "
                    f"(0 <= k < |{name}|) ==> ({index} < {at} <= {clock});"
                )
                segments[key] = name
        constants, symbols = self.trace.segment_view(segments)

        def assume(formula, schema, names, always):
            encoded = self.encoder.encode(
                formula, schema, names, constants=constants, symbols=symbols
            )
            clause = conjunction([encoded.defined, encoded.text])
            if clause != "true":
                # Without the finish phase a rule is certified only on paths that
                # make a call, so it is known only where the clock has moved.
                guard = "" if always else f"({clock} != {index}) ==> "
                self.line(f"assume {{:axiom}} {guard}({clause});")

        for policy in self.policies:
            for rule in policy.specifications:
                if (
                    (_closed(rule.formula) or (kind == "accept" and rule.id in effect.finish))
                    and not rule.argument_sources
                    and _lifts(rule.formula)
                    # A whole-log reference has no segment to stand for it.
                    and all(tool != "*" for _, tool in self.policy_reads[rule.id])
                ):
                    for part in conjuncts(rule.formula):
                        if id(part) not in settle and log_reads(part) & segments.keys():
                            assume(part, self.trace.schema, {}, CheckPhase.FINISH in rule.phases)
        if kind == "accept" and effect.effect != literal(True):
            assume(
                effect.effect,
                {**self.trace.schema, "args": spec.parameters, "result": spec.result},
                {"args": args, "result": result},
                True,
            )
        for key, name in segments.items():
            variable = self.trace.variables[key]
            for line in self.append_lemmas(key, variable, name):
                self.line(line)
            self.line(f"AppendRows({variable}, {name});")
            self.line(f"{variable} := {variable} + {name};")
        self.line(f"{index} := {clock};")
        self.trace.extend(segments, advanced=True)
        marks = []
        for identifier in settle:
            variable, key, _ = self.settling[identifier]
            marks.append(f"{variable} := |{self.trace.variables[key]}|;")
            self.trace.marks[identifier] = self.trace.versions[key], self.trace.counts[key]
            if self.trace.counts[key] is None:
                # Rows this plan appends from here on are known one by one.
                self.trace.tails[key] = self.trace.versions[key], 0
        if marks:
            self.line(" ".join(marks))
        if self.path_calls is not None:
            # A rule that fails on the sub-plan's calls is reported at the invoke.
            self.path_calls.extend(
                (self.location, tool) for log, tool in sorted(frame) if log == "attempts"
            )
