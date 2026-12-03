"""Auditable verification inputs, coverage, assumptions, and outcomes."""

from dataclasses import dataclass
from enum import Enum

from soteria.language.printing import expression_text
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
    # Why nothing is asserted for a rule: no modeled path can change its value,
    # and it holds on the recorded trace.
    skipped: str = ""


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
                            "skipped": item.skipped,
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
class Failure:
    """A location the verifier reported, with the obligations asserted there.

    This is a diagnostic for repair. It is not a counterexample, and an
    obligation without a reported failure is not thereby proved: the verifier
    limits the errors it reports and assumes a failed assertion afterwards.
    """

    line: int
    message: str
    obligations: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.line) is not int or self.line < 1 or type(self.message) is not str:
            raise ValueError("A failure names a generated source line and a message")
        object.__setattr__(self, "obligations", tuple(self.obligations))


@dataclass(frozen=True, slots=True)
class VerificationReport:
    program: VerificationProgram
    backend_version: str
    results: tuple[ObligationResult, ...]
    elapsed_seconds: float
    diagnostics: str = ""
    failures: tuple[Failure, ...] = ()

    def __post_init__(self):
        results = tuple(self.results)
        if tuple(item.obligation for item in results) != self.program.obligations:
            raise ValueError("Report results must cover the exact complete obligation manifest")
        object.__setattr__(self, "results", results)
        failures = tuple(self.failures)
        known = {item.id for item in self.program.obligations}
        if any(
            not isinstance(item, Failure) or not set(item.obligations) <= known
            for item in failures
        ):
            raise ValueError("Failures must refer to obligations in the manifest")
        object.__setattr__(self, "failures", failures)

    @property
    def proved(self) -> bool:
        return all(item.status == ProofStatus.PROVED for item in self.results)


# What an unproved obligation means for the plan's author, by kind. A policy's own
# rule text, or a precondition as written, is added where there is one.
EXPLANATIONS = {
    "tool_precondition": "The arguments of this call may not meet the tool's precondition",
    "plan_precondition": "The plan's inputs may not meet its precondition",
    "decision_precondition": "The inputs of this decision may not meet its precondition",
    "plan_postcondition": "The value returned here may not meet the plan's stated result",
    "plan_effect": "The calls on this path may not be the ones the plan's effect clause states",
    "freshness": "This step uses a value that was read before a write which may have changed "
    "it; read it again after the write",
    "nonblocking": "For some values no branch applies here; add an else branch or a halt()",
    "guard": "This condition may be undefined, for example an index outside its list",
    "update": "This expression may be undefined, for example an index outside its list",
    "arguments": "An argument of this call may be undefined, for example an index outside "
    "its list",
    "decision_arguments": "An input of this decision may be undefined",
}


def failure_diagnostics(report: VerificationReport, policies=(), *, tools=None, plans=None):
    """Planner-facing view of reported failures: what was not proved, and where.

    Each entry names the obligation, its human-readable rule when it is a policy,
    and the plan source location or historical call. ``tools`` and ``plans`` (by
    identifier) let a failed precondition be quoted as its author wrote it.
    Entries that differ only in their generated line are merged. Proof statuses
    are unchanged by this view.
    """
    contracts = {
        "tool_precondition": tools or {},
        "plan_precondition": plans or {},
    }
    rules = {}
    for policy in policies:
        rules[policy.id] = policy.rule
        for spec in policy.specifications:
            rules[spec.id] = spec.message or policy.rule
    obligations = {item.id: item for item in report.program.obligations}
    source_map = report.program.source_map
    assertions = source_map.get("assertions", FrozenMap())
    history = source_map.get("history_assertions", FrozenMap())
    states = source_map.get("states", FrozenMap())
    entries, seen = [], set()
    for failure in report.failures:
        location = {}
        state = assertions.get(str(failure.line))
        if state is not None:
            location["state"] = state
            origin = states.get(state)
            if origin is not None:
                location["plan"] = origin["plan"]
                if origin["source_state"]:
                    location["source_state"] = origin["source_state"]
                if origin["boundary"]:
                    location["boundary"] = origin["boundary"]
                if "line" in origin["span"]:
                    location["source_line"] = origin["span"]["line"]
        past = history.get(str(failure.line))
        if past is not None:
            location["history_call"] = past["call"]
            location["history_index"] = past["index"]
        subjects = [obligations[identifier] for identifier in failure.obligations] or [None]
        for item in subjects:
            entry = {"message": failure.message, **location}
            if item is None:
                entry.update(kind="verifier", generated_line=failure.line)
            else:
                entry.update(kind=item.kind, subject=item.subject)
                if item.phase:
                    entry["phase"] = item.phase
                if item.subject in rules:
                    entry["rule"] = rules[item.subject]
                if item.kind in EXPLANATIONS:
                    entry["explanation"] = EXPLANATIONS[item.kind]
                owner = contracts.get(item.kind, {}).get(item.subject)
                if owner is not None:
                    entry["requires"] = expression_text(owner.contract.requires)
            key = freeze(entry)
            if key not in seen:
                seen.add(key)
                entries.append(key)
    return tuple(entries)
