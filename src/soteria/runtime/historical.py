"""Host-checked historical claims; later observations alone prove no past facts."""

from dataclasses import dataclass
from typing import Protocol

from soteria.interfaces.tools import Effects
from soteria.language.decoding import record
from soteria.language.names import require_id, require_name
from soteria.language.values import Value, fingerprint, freeze, freeze_evidence
from soteria.runtime.evidence import ResolvedEvidence
from soteria.runtime.provenance import EvidenceExpression, evidence_data, evidence_from_data


def configuration_id(config):
    return fingerprint(
        freeze(
            {
                "state": config.state,
                "bindings": config.bindings,
                "observations": config.observations,
                "provenance": config.provenance,
                "path": tuple(
                    (step.transition, step.call_id, step.decision_id) for step in config.path
                ),
            }
        )
    )


@dataclass(frozen=True, slots=True)
class HistoricalBinding:
    id: str
    before_progress: int  # One-based ordinal in the current plan's call/decision timeline.
    configuration: str
    variable: str
    derivation: EvidenceExpression
    receipt: Value = None

    def __post_init__(self):
        for name in (self.id, self.configuration, self.variable):
            require_name(name)
        if type(self.before_progress) is not int or self.before_progress < 1:
            raise ValueError("Historical target must name a positive progress ordinal")
        if not isinstance(self.derivation, EvidenceExpression) or not self.derivation.sources:
            raise ValueError("Historical evidence must refer to recorded tool results")
        freeze_evidence(evidence_data(self.derivation))
        object.__setattr__(self, "receipt", freeze_evidence(self.receipt))


@dataclass(frozen=True, slots=True)
class HistoricalTarget:
    configuration: str
    variable: str
    before_progress: int
    after_call_index: int


@dataclass(frozen=True, slots=True)
class HistoricalValidity:
    """Host attests the exact claim at its target; these reads govern later invalidation."""

    reads: tuple[str, ...] = ("*",)

    def __post_init__(self):
        object.__setattr__(self, "reads", Effects(reads=self.reads, writes=()).reads)


class HistoricalEvidenceChecker(Protocol):
    namespace: str
    version: str

    def validate(
        self,
        claim: HistoricalBinding,
        target: HistoricalTarget,
        evidence: ResolvedEvidence,
        *,
        snapshot,
        history,
    ) -> HistoricalValidity | None: ...


def checker_identity(checker):
    if checker is None:
        return None
    require_id(checker.namespace)
    if type(checker.version) is not str or not checker.version or not callable(checker.validate):
        raise TypeError("Historical checker requires a version and validate method")
    return freeze({"namespace": checker.namespace, "version": checker.version})


def historical_data(claim):
    return freeze(
        {
            "id": claim.id,
            "before_progress": claim.before_progress,
            "configuration": claim.configuration,
            "variable": claim.variable,
            "derivation": evidence_data(claim.derivation),
            "receipt": claim.receipt,
        }
    )


def historical_from_data(value):
    record(
        value, "id before_progress configuration variable derivation receipt", "historical binding"
    )
    return HistoricalBinding(
        value["id"],
        value["before_progress"],
        value["configuration"],
        value["variable"],
        evidence_from_data(value["derivation"]),
        value["receipt"],
    )
