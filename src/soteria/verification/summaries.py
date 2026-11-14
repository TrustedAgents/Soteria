"""Certified universal contracts for the policy-free, read-only subplan fragment.

These summaries are issued only by the service's trusted runner. Caller-created
summaries never enter verification. Writing children and cross-boundary policies
retain exact body inlining; runtime compilation always retains every real call.
"""

from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, replace
from threading import RLock

from soteria.interfaces.tasks import TaskType
from soteria.language.compilation import compile_plan
from soteria.language.plans import Call, Decide, DecisionSpec, ForEach, Invoke, Terminal
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.language.values import fingerprint, freeze
from soteria.verification.dafny.plans import generate_plan, verification_premises
from soteria.verification.reports import VerificationReport

SUMMARY_VERSION = "1"
SUMMARY_TASK = TaskType("soteria.summary")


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
    may_halt: bool
    may_fail: bool

    @property
    def decision(self):
        child = self.definition
        return DecisionSpec(
            "soteria.summary.c" + self.dependency_fingerprint,
            child.parameters,
            child.result,
            child.contract,
            "Certified universal subplan return contract; runtime executes the original body",
        )

    @property
    def data(self):
        return freeze(
            {
                "plan": self.definition.id,
                "scope": "all inputs satisfying the precondition",
                "dependency_fingerprint": self.dependency_fingerprint,
                "certificate": self.report.program.fingerprint,
                "reads": self.reads,
                "writes": (),
                "accepted": "return contract proved",
                "halt_possible": self.may_halt,
                "execution_failure_possible": self.may_fail,
                "integrity_errors": "excluded by proof",
                "trace_guarantees": "none; policies require inlining",
                "lineage_guarantees": "conservative input and read dependencies only",
            }
        )


class SummaryCache:
    def __init__(self, snapshot, runner, *, size=128):
        self.snapshot, self.runner, self.size = snapshot, runner, size
        self._cache = OrderedDict()
        self._inflight = {}
        self._lock = RLock()

    def select(self, root, task_type, *, expansion_limit=4096):
        if self.snapshot.applicable_policies(task_type):
            return ()  # Arbitrary cross-boundary trace formulas cannot be composed.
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
                summary = self.certify(library[identifier], expansion_limit=expansion_limit)
                if summary is not None:
                    selected.append(summary)
        return tuple(selected)

    def certify(self, child, *, expansion_limit=4096):
        settings = self.runner.cache_key() if hasattr(self.runner, "cache_key") else None
        key = fingerprint(
            freeze(
                {
                    "premises": verification_premises(
                        self.snapshot, child, SUMMARY_TASK.id, _default(child.parameters), {}, ()
                    ),
                    "scope": "universal_contract",
                    "summary_version": SUMMARY_VERSION,
                    "expansion_limit": expansion_limit,
                    "runner": id(self.runner),
                    "settings": settings,
                }
            )
        )
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            future = self._inflight.get(key)
            owner = future is None
            if owner:
                future = self._inflight[key] = Future()
        if not owner:
            return future.result()
        try:
            summary = self._certify(child, key, expansion_limit)
            with self._lock:
                if summary is not None and self.size:
                    self._cache[key] = summary
                    while len(self._cache) > self.size:
                        self._cache.popitem(last=False)
            future.set_result(summary)
            return summary
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._lock:
                del self._inflight[key]

    def _certify(self, child, key, expansion_limit):
        tools = {tool.id: tool for tool in self.snapshot.tools}
        compiled = compile_plan(child, tools, {plan.id: plan for plan in self.snapshot.plans})
        reads, may_fail = set(), False
        for state in compiled.plan.states:
            for edge in state.transitions:
                if isinstance(edge.action, Call):
                    tool = tools[edge.action.tool]
                    if tool.effects.writes:
                        return None
                    reads.update(tool.effects.reads)
                    may_fail = True
                elif isinstance(edge.action, Decide):
                    # Opaque decisions are explicit runtime assumptions, not an
                    # independently certified total procedure in this fragment.
                    return None
        contract_snapshot = replace(self.snapshot, policies=(), task_types=(SUMMARY_TASK,))
        program = generate_plan(
            contract_snapshot,
            child,
            SUMMARY_TASK.id,
            _default(child.parameters),
            {},
            expansion_limit=expansion_limit,
            universal_inputs=True,
        )
        report = self.runner.verify(program)
        if report.program != program:
            raise ValueError("Subplan verifier returned a report for a different program")
        if not report.proved:
            return None
        return CertifiedSummary(
            child,
            report,
            key,
            tuple(sorted(reads)),
            any(state.terminal == Terminal.HALT for state in compiled.plan.states),
            may_fail,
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
):
    summaries = cache.select(plan, task_type, expansion_limit=expansion_limit)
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
        )
    definitions = {summary.definition.id: summary.decision for summary in summaries}
    reads = {summary.decision.id: summary.reads for summary in summaries}
    outcomes = {summary.decision.id: summary.may_halt or summary.may_fail for summary in summaries}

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
        summary_reads=reads,
        summary_outcomes=outcomes,
    )
    assumptions = {(item.kind, item.subject): item for item in program.assumptions}
    for summary in summaries:
        for assumption in summary.report.program.assumptions:
            if assumption.kind == "tool_contract":
                assumptions[assumption.kind, assumption.subject] = assumption
        identifier = summary.decision.id
        from soteria.verification.reports import Assumption

        assumptions["subplan_summary", identifier] = Assumption(
            "subplan_summary",
            identifier,
            f"Universal contract of {summary.definition.id} certified by "
            f"{summary.report.program.fingerprint}; original input values are snapshotted; "
            "read and input dependencies are retained, halts/failures do not return. "
            "No cross-boundary trace or value-flow guarantee is assumed.",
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
