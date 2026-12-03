"""Certified sub-plan contracts for compositional verification (paper §2.4, A.3.3).

A library sub-plan is verified once per task type and context: for every input
satisfying its precondition, against the task's policies, starting from an empty
trace. A parent then checks the sub-plan's precondition at the call site and uses
the certificate instead of re-verifying the body.

With trace contracts (design D20, the default) the certificate describes what a
call adds to the tool-call trace, and the parent appends that to its own trace:

- Proved at every exit: the prefix-closed policies. Proved at accepting exits: the
  return contract and the declared effect clause (``PlanContract.effect``).
- Tried at accepting exits: every other finish policy, each in its own branch.
  Certification runs again without the ones the verifier reports as failed, so a
  certificate is always one completely proved program. The proved ones are
  recorded; a sub-plan can be certified without meeting a goal itself.
- Recorded per exit (accept, halt, failure): the logs that exit can append to,
  read off the fully inlined body.

At each exit of an invocation the parent adds a segment of unknown rows to each
log in that exit's frame that a formula reads, and checks its own policies over the
full logs as usual. What the certificate proved for the exit is used in two ways.
A conjunct ``all(P(c) for c in log)`` of a prefix-closed policy is settled for the
sub-plan's rows if ``P(c)`` stays true with earlier rows in front and later rows
behind (``settled_by_certificate``): the parent asserts it for its own rows at the
call and leaves the rows up to the segment out of later assertions. Every other
clause is assumed over the segments alone. A clause is never assumed over the logs
after the call: a policy proved for the sub-plan's rows says nothing about the
parent's earlier ones. Only formulas that compare row indices with each other are
used, since the sub-plan's rows have other indices in each caller.

The parent knows the sub-plan's calls only through these clauses. A parent that
needs more, such as a value the sub-plan observed, needs it in the result and in an
effect clause. The result stays usable after the sub-plan's own writes, like a tool
call's: the certificate proves that the body returns a value those writes did not
make stale. Not certified for use by a parent, and therefore inlined: a sub-plan
with an opaque decision, one whose certification fails, and every sub-plan of a
task with a value-flow policy or with a policy that is checked at call boundaries
and is not prefix-closed (no clause covers the boundaries inside the sub-plan). A
plan proposed on its own is admitted from its certificate only if every finish
policy was proved; the session history is not part of that check.

Without trace contracts (``trace_contracts=False``, kept as a measurement
baseline) the parent assumes only the return contract. The sub-plan's calls are
then missing from the parent's trace, so the proof says nothing about policies
that span the call: it can reject a conforming parent and prove a violating one.

Runtime compilation always executes the original body. These summaries are issued
only by the service's trusted runner. Caller-created summaries never enter
verification.
"""

from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
from threading import RLock

from soteria.interfaces.policies import CheckPhase
from soteria.language.closure import prefix_closed, trace_clause
from soteria.language.compilation import compile_plan
from soteria.language.expressions import literal
from soteria.language.plans import Call, Decide, DecisionSpec, ForEach, Invoke, Terminal
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.language.values import FrozenMap, fingerprint, freeze
from soteria.verification.dafny.lemmas import LemmaLibrary
from soteria.verification.dafny.plans import (
    TERMINAL,
    SummaryEffect,
    generate_plan,
    policy_placements,
    verification_premises,
)
from soteria.verification.reports import Assumption, VerificationReport

SUMMARY_VERSION = "3"
# A certificate is proved once and then admits every use, so it may take longer
# than one proof. The largest library certificates here (round-trip booking and
# round-trip flight change) take 12 to 14 s; the limit leaves room for a loaded
# machine. A plan that is not certified in that time is inlined and verified for
# each use.
CERTIFICATION_SECONDS = 30
# Verifier runs for one certificate: with every finish rule, then without the ones
# reported as failed, then with none.
CERTIFICATION_RUNS = 3


def _default(typ):
    if isinstance(typ, RecordType):
        return {name: _default(field) for name, field in typ.fields}
    if isinstance(typ, SequenceType):
        return ()
    return {Primitive.BOOL: False, Primitive.INT: 0, Primitive.STRING: "", Primitive.UNIT: None}[
        typ
    ]


@dataclass(frozen=True, slots=True)
class CertifiedSummary:
    definition: object
    report: VerificationReport
    dependency_fingerprint: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    may_halt: bool
    may_fail: bool
    task_type: str = ""
    # Trace contract (None without one): the logs each exit can append to, as
    # (accept, halt, failure) with None for an exit the plan does not have, and
    # the finish rules, other than prefix-closed ones, by outcome.
    frames: tuple | None = None
    finish_proved: tuple[str, ...] = ()
    finish_unproved: tuple[str, ...] = ()

    @property
    def decision(self):
        child = self.definition
        return DecisionSpec(
            "soteria.summary.c" + self.dependency_fingerprint,
            child.parameters,
            child.result,
            # The effect clause is not part of the decision: the parent assumes it
            # over the rows the call adds (``effect``).
            replace(child.contract, effect=literal(True)),
            "Certified universal subplan contract; runtime executes the original body",
        )

    @property
    def effect(self) -> SummaryEffect | None:
        """What a call adds to its caller's trace; None without a trace contract."""
        if self.frames is None:
            return None
        accept, halt, failure = self.frames
        return SummaryEffect(
            accept, halt, failure, self.finish_proved, trace_clause(self.definition.contract.effect)
        )

    @property
    def complete(self) -> bool:
        """Whether the certificate proves every finish rule, as a plan on its own must."""
        return not self.finish_unproved

    @property
    def data(self):
        return freeze(
            {
                "plan": self.definition.id,
                "task_type": self.task_type,
                "scope": "all inputs satisfying the precondition",
                "dependency_fingerprint": self.dependency_fingerprint,
                "certificate": self.report.program.fingerprint,
                "reads": self.reads,
                "writes": self.writes,
                "accepted": "return contract proved",
                "halt_possible": self.may_halt,
                "execution_failure_possible": self.may_fail,
                "integrity_errors": "excluded by proof",
                "trace_guarantees": "the sub-plan's own calls satisfy every task policy "
                "from an empty trace; policies spanning the call boundary are runtime checked"
                if self.frames is None
                else "over the rows a call adds: prefix-closed policies at every exit, and "
                "the listed finish policies and the effect clause at accepting exits; "
                "the caller checks its policies over its whole trace",
                "lineage_guarantees": "conservative input and read dependencies only",
                **(
                    {}
                    if self.frames is None
                    else {
                        "frames": {
                            name: None if frame is None else tuple(sorted(frame))
                            for name, frame in zip(
                                ("accept", "halt", "failure"), self.frames, strict=True
                            )
                        },
                        "finish_policies_proved": self.finish_proved,
                        "finish_policies_not_proved": self.finish_unproved,
                        "effect_clause": self.definition.contract.has_effect,
                    }
                ),
            }
        )


def exit_frames(plan):
    """The logs each exit of a fully inlined body can append to.

    Returns ``(accept, halt, failure)``: sets of ``(log, tool)``, or ``None`` for an
    exit the plan does not have. An accepting or halting path appends an attempt
    and a result row for each of its calls. A failure exit follows a call that did
    not return: the rows of the calls before it, and its attempt. Guards are
    ignored, so a frame may hold a log that no feasible path reaches; that only
    weakens what a caller assumes. Integrity-error states are not exits: the
    certificate proves them unreachable.
    """
    states = {state.id: state for state in plan.states}
    incoming = {name: set() for name in states}
    for state in plan.states:
        for edge in state.transitions:
            incoming[edge.target].add(state.id)
    before = {name: frozenset() for name in states}
    exits = {Terminal.ACCEPT: None, Terminal.HALT: None}
    failure = None
    for name in TopologicalSorter(incoming).static_order():
        state = states[name]
        if state.terminal in exits:
            exits[state.terminal] = (exits[state.terminal] or frozenset()) | before[name]
        for edge in state.transitions:
            after = before[name]
            if isinstance(edge.action, Call):
                attempt = ("attempts", edge.action.tool)
                failure = (failure or frozenset()) | after | {attempt}
                after = after | {attempt, ("results", edge.action.tool)}
            before[edge.target] = before[edge.target] | after
    return exits[Terminal.ACCEPT] or frozenset(), exits[Terminal.HALT], failure


def _failed_finish_rules(report, candidates) -> frozenset:
    """The finish rules a failed certification run blames, if it blames nothing else.

    An empty result means the report does not single out finish rules: a required
    assertion failed, a failure has no attribution, or the run timed out.
    """
    obligations = {item.id: item for item in report.program.obligations}
    failed = set()
    for failure in report.failures:
        if not failure.obligations:
            return frozenset()
        for identifier in failure.obligations:
            item = obligations[identifier]
            if item.kind != "policy" or item.phase != TERMINAL or item.subject not in candidates:
                return frozenset()
            failed.add(item.subject)
    return frozenset(failed)


class SummaryCache:
    def __init__(self, snapshot, runner, *, size=128, trace_contracts=True):
        self.snapshot, self.runner, self.size = snapshot, runner, size
        self.trace_contracts = trace_contracts
        # Append lemmas this runner has proved; parents state them without proof.
        self.lemmas = LemmaLibrary(runner, seconds=CERTIFICATION_SECONDS)
        self._cache = OrderedDict()
        # Plans that failed certification, so a timeout is not paid on every use.
        # They are inlined instead, which is what verification did before. A new
        # runner gets a new cache, and with it a new attempt.
        self._rejected = OrderedDict()
        self._inflight = {}
        self._lock = RLock()

    def select(self, root, task_type, context=FrozenMap(), *, expansion_limit=4096):
        """Certificates for every library sub-plan the root can reach."""
        if any(
            spec.argument_sources
            for policy in self.snapshot.applicable_policies(task_type)
            for spec in policy.specifications
        ):
            # A contract carries no value provenance, so a value-flow policy over a
            # sub-plan's result needs its body: such tasks keep exact inlining.
            return ()
        if self.trace_contracts and any(
            phase.value in policy_placements(spec)
            for policy in self.snapshot.applicable_policies(task_type)
            for spec in policy.specifications
            for phase in (CheckPhase.BEFORE_CALL, CheckPhase.AFTER_CALL)
        ):
            # A policy that is not prefix-closed and is checked at call boundaries
            # must hold at the boundaries inside a sub-plan, over the caller's rows
            # and part of the sub-plan's. No exit clause speaks of those points.
            return ()
        library = {plan.id: plan for plan in self.snapshot.plans}
        needed = set()
        pending = [root]
        while pending:
            for state in pending.pop().states:
                for edge in state.transitions:
                    action = edge.action
                    if isinstance(action, (Invoke, ForEach)) and action.plan not in needed:
                        needed.add(action.plan)
                        if action.plan in library:
                            pending.append(library[action.plan])
        selected = []
        for identifier in sorted(needed):
            if identifier in library:
                summary = self.certify(
                    library[identifier], task_type, context, expansion_limit=expansion_limit
                )
                if summary is not None:
                    selected.append(summary)
        return tuple(selected)

    def key(self, child, task_type, context=FrozenMap(), *, expansion_limit=4096):
        settings = self.runner.cache_key() if hasattr(self.runner, "cache_key") else None
        return fingerprint(
            freeze(
                {
                    "premises": verification_premises(
                        self.snapshot, child, task_type, _default(child.parameters), context, ()
                    ),
                    "scope": "universal_contract",
                    "summary_version": SUMMARY_VERSION,
                    "trace_contracts": self.trace_contracts,
                    "expansion_limit": expansion_limit,
                    "runner": id(self.runner),
                    "settings": settings,
                    "certification_seconds": CERTIFICATION_SECONDS,
                }
            )
        )

    def certify(self, child, task_type, context=FrozenMap(), *, expansion_limit=4096):
        context = freeze({} if context is None else context)
        key = self.key(child, task_type, context, expansion_limit=expansion_limit)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            if key in self._rejected:
                return None
            future = self._inflight.get(key)
            owner = future is None
            if owner:
                future = self._inflight[key] = Future()
        if not owner:
            return future.result()
        try:
            summary = self._certify(child, task_type, context, key, expansion_limit)
            with self._lock:
                target = self._rejected if summary is None else self._cache
                if self.size:
                    target[key] = summary
                    while len(target) > self.size:
                        target.popitem(last=False)
            future.set_result(summary)
            return summary
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._lock:
                del self._inflight[key]

    def _certify(self, child, task_type, context, key, expansion_limit):
        tools = {tool.id: tool for tool in self.snapshot.tools}
        # The fully inlined body gives the effects of every nested call.
        compiled = compile_plan(child, tools, {plan.id: plan for plan in self.snapshot.plans})
        reads, writes, may_fail = set(), set(), False
        for state in compiled.plan.states:
            for edge in state.transitions:
                if isinstance(edge.action, Call):
                    tool = tools[edge.action.tool]
                    reads.update(tool.effects.reads)
                    writes.update(tool.effects.writes)
                    may_fail = True
                elif isinstance(edge.action, Decide):
                    # Opaque decisions are explicit runtime assumptions, not an
                    # independently certified total procedure in this fragment.
                    return None
        limited = getattr(self.runner, "limited", None)
        runner = limited(CERTIFICATION_SECONDS) if limited is not None else self.runner

        def run(finish_rules):
            program = generate_with_summaries(
                self,
                child,
                task_type,
                _default(child.parameters),
                context,
                (),
                expansion_limit=expansion_limit,
                universal_inputs=True,
                finish_rules=finish_rules,
            )
            report = runner.verify(program)
            if report.program != program:
                raise ValueError("Subplan verifier returned a report for a different program")
            return report

        candidates = remaining = ()
        if self.trace_contracts:
            # Finish rules that are not prefix-closed are optional: a sub-plan need
            # not meet the task's goal itself.
            candidates = remaining = tuple(
                spec.id
                for policy in self.snapshot.applicable_policies(task_type)
                for spec in policy.specifications
                if TERMINAL in policy_placements(spec) and not prefix_closed(spec.formula)
            )
        for attempt in range(CERTIFICATION_RUNS):
            report = run(remaining if self.trace_contracts else None)
            if report.proved or not remaining:
                break
            # Silence about an assertion is not a proof, so the rules kept are
            # those of a later run that proves completely.
            failed = _failed_finish_rules(report, remaining) if attempt == 0 else ()
            remaining = tuple(item for item in remaining if item not in failed) if failed else ()
        if not report.proved:
            return None
        return CertifiedSummary(
            child,
            report,
            key,
            tuple(sorted(reads)),
            tuple(sorted(writes)),
            any(state.terminal == Terminal.HALT for state in compiled.plan.states),
            may_fail,
            task_type,
            exit_frames(compiled.plan) if self.trace_contracts else None,
            remaining,
            tuple(item for item in candidates if item not in remaining),
        )


def generate_with_summaries(
    cache,
    plan,
    task_type,
    bindings,
    context,
    history,
    *,
    expansion_limit=4096,
    compilation_cache=None,
    universal_inputs=False,
    selected=None,
    finish_rules=None,
):
    summaries = (
        cache.select(plan, task_type, context, expansion_limit=expansion_limit)
        if selected is None
        else selected
    )
    if not summaries:
        return generate_plan(
            cache.snapshot,
            plan,
            task_type,
            bindings,
            context,
            history,
            expansion_limit=expansion_limit,
            compilation_cache=compilation_cache,
            universal_inputs=universal_inputs,
            finish_rules=finish_rules,
        )
    definitions = {summary.definition.id: summary.decision for summary in summaries}
    reads = {summary.decision.id: summary.reads for summary in summaries}
    writes = {summary.decision.id: summary.writes for summary in summaries}
    outcomes = {summary.decision.id: (summary.may_halt, summary.may_fail) for summary in summaries}
    effects = {
        summary.decision.id: summary.effect for summary in summaries if summary.effect is not None
    }

    class SummaryCompilation:
        snapshot = cache.snapshot

        def compile(self, root):
            return compile_plan(
                root,
                {tool.id: tool for tool in self.snapshot.tools},
                {child.id: child for child in self.snapshot.plans},
                state_limit=10000 if compilation_cache is None else compilation_cache.state_limit,
                summaries=definitions,
            )

    program = generate_plan(
        cache.snapshot,
        plan,
        task_type,
        bindings,
        context,
        history,
        expansion_limit=expansion_limit,
        compilation_cache=SummaryCompilation(),
        universal_inputs=universal_inputs,
        summary_reads=reads,
        summary_writes=writes,
        summary_outcomes=outcomes,
        summary_effects=effects,
        finish_rules=finish_rules,
        lemmas=cache.lemmas,
    )
    assumptions = {(item.kind, item.subject): item for item in program.assumptions}
    for summary in summaries:
        for assumption in summary.report.program.assumptions:
            if assumption.kind in ("tool_contract", "contract_satisfiability"):
                assumptions.setdefault((assumption.kind, assumption.subject), assumption)
        identifier = summary.decision.id
        assumptions["subplan_summary", identifier] = Assumption(
            "subplan_summary",
            identifier,
            f"Universal contract of {summary.definition.id} certified by "
            f"{summary.report.program.fingerprint}; original input values are snapshotted; "
            "read and input dependencies are retained and its writes invalidate observations; "
            "a halt ends this plan. "
            + (
                "Its calls are not in this plan's trace: policies "
                "spanning the boundary are checked by the runtime monitor."
                if summary.effect is None
                else "Its calls enter this plan's trace as unknown rows, constrained only by "
                "the clauses certified for them; this plan's policies are checked over "
                "the whole trace."
            ),
        )
    return replace(
        program,
        assumptions=tuple(assumptions.values()),
        source_map=freeze(
            {
                **program.source_map,
                "summaries": tuple(summary.data for summary in summaries),
            }
        ),
    )
