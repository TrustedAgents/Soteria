"""Issue proof artifacts and validate their exact premises at admission."""

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from uuid import uuid4
from weakref import WeakValueDictionary

from soteria.interfaces.configuration import ConfigurationSnapshot
from soteria.language.cache import CompilationCache
from soteria.language.plans import PlanDefinition
from soteria.language.validation import PlanValidationError
from soteria.language.values import freeze
from soteria.verification.dafny.expressions import TranslationError
from soteria.verification.dafny.plans import generate_plan, verification_premises
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import (
    Obligation,
    ObligationResult,
    ProofStatus,
    VerificationProgram,
    VerificationReport,
)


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
    """

    def __init__(
        self,
        snapshot: ConfigurationSnapshot,
        runner: DafnyRunner | None = None,
        *,
        cache_size: int = 128,
        expansion_limit: int = 4096,
    ):
        if type(cache_size) is not int or cache_size < 0:
            raise ValueError("Cache size must be a nonnegative integer")
        self.snapshot = snapshot
        self.runner = runner or DafnyRunner()
        self.cache_size, self.expansion_limit = cache_size, expansion_limit
        self._cache: OrderedDict[str, PlanArtifact] = OrderedDict()
        self._issued: WeakValueDictionary[str, PlanArtifact] = WeakValueDictionary()
        self._lock = RLock()
        self.compilation = CompilationCache(snapshot, size=cache_size)

    def verify(self, plan, task_type, bindings, context, history=()) -> PlanArtifact:
        bindings, context, history = freeze(bindings), freeze(context), tuple(history)
        try:
            program = generate_plan(
                self.snapshot,
                plan,
                task_type,
                bindings,
                context,
                history,
                expansion_limit=self.expansion_limit,
                compilation_cache=self.compilation,
            )
        except (TranslationError, PlanValidationError) as exc:
            return self._generation_failure(plan, task_type, bindings, context, history, exc)
        key = program.fingerprint
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            report = self.runner.verify(program)
            if report.program != program:
                raise AdmissionError("Verifier returned a report for a different program")
            artifact = self._issue(plan, report)
            # Errors and timeouts can change on retry; cache only complete proofs.
            if report.proved and self.cache_size:
                self._cache[key] = artifact
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            return artifact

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
