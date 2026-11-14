"""Issue proof artifacts and validate their exact premises at admission."""

from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, replace
from threading import BoundedSemaphore, RLock
from uuid import uuid4
from weakref import WeakValueDictionary

from soteria.interfaces.configuration import ConfigurationSnapshot
from soteria.language.cache import CompilationCache
from soteria.language.compilation import CompilationError
from soteria.language.plans import PlanDefinition
from soteria.language.validation import PlanValidationError
from soteria.language.values import fingerprint, freeze
from soteria.verification.dafny.expressions import TranslationError
from soteria.verification.dafny.plans import generate_plan, verification_premises
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reachability import ReachabilityStatus, analyze_reachability
from soteria.verification.reports import (
    Obligation,
    ObligationResult,
    ProofStatus,
    VerificationProgram,
    VerificationReport,
)
from soteria.verification.summaries import SUMMARY_VERSION, SummaryCache, generate_with_summaries


class AdmissionError(ValueError):
    pass


@dataclass(frozen=True, slots=True, weakref_slot=True)
class PlanArtifact:
    plan: PlanDefinition
    report: VerificationReport
    receipt: str


class VerificationService:
    """Trusted backend boundary; receipts are process-local, not serialized proofs.

    Caller-created reports cannot establish proof authority. Importing a report
    from another process requires reverification, even if its content hashes match.
    A host may explicitly trust a different runner implementation when constructing
    this service; model-supplied plan text cannot select a runner.

    Custom runners must support concurrent calls (or set ``max_workers=1``).
    Mutable trusted runner settings must be exposed by a ``cache_key()`` method;
    the built-in runner's executable and timeout are included automatically.
    """

    def __init__(
        self,
        snapshot: ConfigurationSnapshot,
        runner: DafnyRunner | None = None,
        *,
        cache_size: int = 128,
        expansion_limit: int = 4096,
        max_workers: int = 4,
        modular: bool = False,
        reachability_scope: str | None = None,
    ):
        if type(cache_size) is not int or cache_size < 0:
            raise ValueError("Cache size must be a nonnegative integer")
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("Worker limit must be a positive integer")
        if type(modular) is not bool:
            raise TypeError("Modular verification must be a boolean")
        if reachability_scope not in (None, "concrete_session", "parameterized_inputs"):
            raise ValueError("Unknown reachability scope")
        self.snapshot = snapshot
        self.runner = runner or DafnyRunner()
        self.cache_size, self.expansion_limit = cache_size, expansion_limit
        self.modular = modular
        self.reachability_scope = reachability_scope
        self._summaries = SummaryCache(snapshot, self.runner, size=cache_size)
        self._cache: OrderedDict[str, PlanArtifact] = OrderedDict()
        self._programs: OrderedDict[str, VerificationProgram] = OrderedDict()
        self._inflight: dict[str, Future] = {}
        self._workers = BoundedSemaphore(max_workers)
        self._issued: WeakValueDictionary[str, PlanArtifact] = WeakValueDictionary()
        self._lock = RLock()
        self.compilation = CompilationCache(snapshot, size=cache_size)

    def verify(self, plan, task_type, bindings, context, history=()) -> PlanArtifact:
        bindings, context, history = freeze(bindings), freeze(context), tuple(history)
        # Key before generation: source maps, child definitions, exact historical
        # evidence, and semantic versions are all included in these premises.
        settings = self.runner.cache_key() if hasattr(self.runner, "cache_key") else None
        limit = self.expansion_limit
        key = fingerprint(
            freeze(
                {
                    "premises": verification_premises(
                        self.snapshot, plan, task_type, bindings, context, history
                    ),
                    "expansion_limit": limit,
                    "compilation_state_limit": self.compilation.state_limit,
                    "runner": id(self.runner),
                    "runner_settings": settings,
                    "modular": self.modular,
                    "summary_version": SUMMARY_VERSION,
                    "reachability_scope": self.reachability_scope,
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
            with self._workers:
                artifact = self._verify(key, plan, task_type, bindings, context, history, limit)
            with self._lock:
                # Errors and timeouts can change on retry; cache only complete proofs.
                if artifact.report.proved:
                    self._remember(self._cache, key, artifact)
            future.set_result(artifact)
            return artifact
        except BaseException as exc:
            # Cancellation and verifier exceptions must release every same-key waiter.
            future.set_exception(exc)
            raise
        finally:
            with self._lock:
                del self._inflight[key]

    def _remember(self, cache, key, value):
        if self.cache_size:
            cache[key] = value
            cache.move_to_end(key)
            while len(cache) > self.cache_size:
                cache.popitem(last=False)

    def _verify(self, key, plan, task_type, bindings, context, history, limit):
        with self._lock:
            program = self._programs.get(key)
            if program is not None:
                self._programs.move_to_end(key)
        if program is None:
            try:
                with self._lock:
                    if self._summaries.runner is not self.runner:
                        self._summaries = SummaryCache(
                            self.snapshot, self.runner, size=self.cache_size
                        )
                generate = generate_with_summaries if self.modular else generate_plan
                program = generate(
                    self._summaries if self.modular else self.snapshot,
                    plan,
                    task_type,
                    bindings,
                    context,
                    history,
                    expansion_limit=limit,
                    compilation_cache=self.compilation,
                )
            except CompilationError as exc:
                return self._generation_failure(
                    plan, task_type, bindings, context, history, TranslationError(str(exc))
                )
            except (TranslationError, PlanValidationError) as exc:
                return self._generation_failure(plan, task_type, bindings, context, history, exc)
            with self._lock:
                self._remember(self._programs, key, program)
        report = self.runner.verify(program)
        if report.program != program:
            raise AdmissionError("Verifier returned a report for a different program")
        if self.reachability_scope is not None:
            report = self._with_reachability(
                report, plan, task_type, bindings, context, history, limit
            )
        return self._issue(plan, report)

    def _with_reachability(self, report, plan, task_type, bindings, context, history, limit):
        analysis = analyze_reachability(
            self.snapshot,
            plan,
            task_type,
            bindings,
            context,
            history,
            scope=self.reachability_scope,
            runner=self.runner,
            expansion_limit=limit,
        )
        results, states = list(report.results), []
        elapsed = report.elapsed_seconds
        for state in analysis.states:
            states.append(
                {
                    "state": state.state,
                    "source": state.source,
                    "status": state.status.value,
                    "required": state.required,
                    "existence": None
                    if state.existence is None
                    else state.existence.program.fingerprint,
                    "absence": None if state.absence is None else state.absence.program.fingerprint,
                }
            )
            elapsed += sum(
                item.elapsed_seconds
                for item in (state.existence, state.absence)
                if item is not None
            )
            if state.required:
                status = {
                    ReachabilityStatus.REACHABLE: ProofStatus.PROVED,
                    ReachabilityStatus.UNREACHABLE: ProofStatus.DISPROVED,
                    ReachabilityStatus.UNKNOWN: ProofStatus.UNKNOWN,
                    ReachabilityStatus.UNSUPPORTED: ProofStatus.UNSUPPORTED,
                }[state.status]
                message = f"{analysis.scope}: {state.status.value}"
                if state.status == ReachabilityStatus.UNREACHABLE:
                    message += "; the negation of the existential predicate was separately proved"
                if state.diagnostics:
                    message += "; " + state.diagnostics
                obligation = Obligation(
                    f"reachability:{state.state}",
                    "state_reachability",
                    state.state,
                    analysis.scope,
                    unsupported=state.diagnostics if status == ProofStatus.UNSUPPORTED else "",
                )
                results.append(ObligationResult(obligation, status, message))
        program = replace(
            report.program,
            premises=analysis.premises,
            obligations=tuple(item.obligation for item in results),
            source_map=freeze(
                {
                    **report.program.source_map,
                    "reachability": {
                        "scope": analysis.scope,
                        "states": states,
                    },
                }
            ),
        )
        return replace(report, program=program, results=tuple(results), elapsed_seconds=elapsed)

    def validate(self, artifact, task_type, bindings, context, history=()) -> None:
        with self._lock:
            if (
                not isinstance(artifact, PlanArtifact)
                or self._issued.get(artifact.receipt) is not artifact
            ):
                raise AdmissionError("Artifact was not issued by this trusted verification service")
        if not artifact.report.proved:
            raise AdmissionError("Verified admission requires every obligation to be proved")
        expected = verification_premises(
            self.snapshot, artifact.plan, task_type, bindings, context, history
        )
        if self.reachability_scope is not None:
            expected = freeze(
                {
                    **expected,
                    "reachability_scope": self.reachability_scope,
                    "reachability_model": "successful_contract_paths_v1",
                    "reachability_expansion_limit": self.expansion_limit,
                }
            )
        if artifact.report.program.premises != expected:
            raise AdmissionError(
                "Proof premises differ from current configuration, task, inputs, or history"
            )

    def _issue(self, plan, report):
        artifact = PlanArtifact(plan, report, uuid4().hex)
        with self._lock:
            self._issued[artifact.receipt] = artifact
        return artifact

    def _generation_failure(self, plan, task_type, bindings, context, history, error):
        status = (
            ProofStatus.UNSUPPORTED if isinstance(error, TranslationError) else ProofStatus.ERROR
        )
        obligations = [Obligation("generation", "generation", plan.id)]
        for policy in self.snapshot.applicable_policies(task_type):
            if not policy.specifications:
                obligations.append(
                    Obligation(
                        f"o{len(obligations)}",
                        "policy",
                        policy.id,
                        unsupported="Policy has no formal specification",
                    )
                )
            for spec in policy.specifications:
                for phase in spec.phases:
                    obligations.append(
                        Obligation(f"o{len(obligations)}", "policy", spec.id, phase.value)
                    )
        program = VerificationProgram(
            "",
            tuple(obligations),
            (),
            verification_premises(self.snapshot, plan, task_type, bindings, context, history),
        )
        report = VerificationReport(
            program,
            "not invoked",
            tuple(
                ObligationResult(
                    item,
                    ProofStatus.UNSUPPORTED if item.unsupported else status,
                    item.unsupported or str(error),
                )
                for item in obligations
            ),
            0,
            str(error),
        )
        return self._issue(plan, report)
