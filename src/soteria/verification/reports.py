"""Auditable verification inputs, coverage, assumptions, and outcomes."""

from dataclasses import dataclass
from enum import Enum

from soteria.language.values import FrozenMap, fingerprint, freeze


class ProofStatus(str, Enum):
    PROVED = "proved"
    DISPROVED = "disproved"  # Validated counterexample or separately proved negation.
    UNKNOWN = "unknown"
    UNSUPPORTED = "unsupported"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class Obligation:
    id: str
    kind: str
    subject: str
    phase: str = ""
    lines: tuple[int, ...] = ()
    unsupported: str = ""


@dataclass(frozen=True, slots=True)
class Assumption:
    kind: str
    subject: str
    description: str


@dataclass(frozen=True, slots=True)
class VerificationProgram:
    source: str
    obligations: tuple[Obligation, ...]
    assumptions: tuple[Assumption, ...]
    premises: FrozenMap
    symbols: tuple[str, ...] = ("VerifyPlan",)
    source_map: FrozenMap = FrozenMap()

    def __post_init__(self):
        object.__setattr__(self, "premises", freeze(self.premises))
        object.__setattr__(self, "source_map", freeze(self.source_map))
        for field in ("obligations", "assumptions", "symbols"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        ids = [item.id for item in self.obligations]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("The obligation manifest must be nonempty with unique IDs")
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("A program must name every expected verification method")

    @property
    def fingerprint(self) -> str:
        return fingerprint(
            freeze(
                {
                    "source": self.source,
                    "premises": self.premises,
                    "symbols": self.symbols,
                    "source_map": self.source_map,
                    "obligations": tuple(
                        {
                            "id": item.id,
                            "kind": item.kind,
                            "subject": item.subject,
                            "phase": item.phase,
                            "lines": item.lines,
                            "unsupported": item.unsupported,
                        }
                        for item in self.obligations
                    ),
                    "assumptions": tuple(
                        {
                            "kind": item.kind,
                            "subject": item.subject,
                            "description": item.description,
                        }
                        for item in self.assumptions
                    ),
                }
            )
        )


@dataclass(frozen=True, slots=True)
class ObligationResult:
    obligation: Obligation
    status: ProofStatus
    message: str = ""


@dataclass(frozen=True, slots=True)
class VerificationReport:
    program: VerificationProgram
    backend_version: str
    results: tuple[ObligationResult, ...]
    elapsed_seconds: float
    diagnostics: str = ""

    def __post_init__(self):
        results = tuple(self.results)
        if tuple(item.obligation for item in results) != self.program.obligations:
            raise ValueError("Report results must cover the exact complete obligation manifest")
        object.__setattr__(self, "results", results)

    @property
    def proved(self) -> bool:
        return all(item.status == ProofStatus.PROVED for item in self.results)
