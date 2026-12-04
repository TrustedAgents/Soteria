"""Auditable verification inputs, coverage, assumptions, and outcomes."""

from dataclasses import dataclass
from enum import Enum

from soteria.language.expressions import (
    Field,
    Operation,
    Quantifier,
    Record,
    dependencies,
    evaluate,
)
from soteria.language.plans import Call
from soteria.language.printing import expression_text
from soteria.language.substitution import substitute
from soteria.language.values import FrozenMap, fingerprint, freeze
from soteria.runtime.events import OutcomeStatus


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
    "tool_precondition": "The arguments of this call may not meet the tool's precondition. "
    "Nothing proves it from earlier results; test it before the call (if ...:) and decide "
    "what happens otherwise",
    "plan_precondition": "The plan's inputs may not meet its precondition. Nothing proves it "
    "from earlier results; test it before the invocation (if ...:) and decide what happens "
    "otherwise",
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


def _fold_fields(expr):
    """``{a: x}.a`` as ``x``: a precondition read through the call's own arguments."""
    if isinstance(expr, Field):
        record = _fold_fields(expr.record)
        if isinstance(record, Record):
            for name, value in record.fields:
                if name == expr.name:
                    return value
        return Field(record, expr.name)
    if isinstance(expr, Record):
        return Record(tuple((name, _fold_fields(value)) for name, value in expr.fields))
    if isinstance(expr, Operation):
        return Operation(expr.operator, tuple(_fold_fields(value) for value in expr.operands))
    if isinstance(expr, Quantifier):
        return Quantifier(
            expr.kind, expr.variable, _fold_fields(expr.source), _fold_fields(expr.predicate)
        )
    return expr


def _precondition_at_call(requires, plan, state, tool):
    """A tool's precondition with the call's argument expressions put in for ``args``.

    The call is the one to ``tool`` leaving ``state`` of ``plan`` as its author
    wrote it, so the text uses the author's own names (``len(r.items) >= 1``,
    not ``len(args.items) >= 1``). None when that call cannot be identified.
    """
    calls = [
        transition.action
        for item in getattr(plan, "states", ())
        if item.id == state
        for transition in item.transitions
        if getattr(transition.action, "tool", None) == tool
    ]
    if len(calls) != 1:
        return None
    arguments = Record(tuple((binding.name, binding.value) for binding in calls[0].arguments))
    if "args" in {binding.name for binding in calls[0].arguments}:
        return None  # An argument named ``args`` would be captured.
    return expression_text(_fold_fields(substitute(requires, {"args": arguments})))


# A rule over a tool's results can fail at a call that repeats one already made:
# the proof knows a result only once the call is made, so the repeated call may
# return something else. Planners that re-run a lookup at the start of every
# segment (an identity lookup before each write) otherwise read only that the rule
# might not hold, and repeat the call in each repair.
REPEATED_CALL = (
    "This call repeats event {event} with the same arguments. The rule constrains calls "
    "to this tool, and the proof does not assume a repeated call returns what it returned "
    "before. Use the result recorded in event {event} instead of making the call again"
)


def _repeated_call(plan, state, history):
    """The index of a successful recorded call that the call leaving ``state`` repeats.

    Only a call whose arguments are all constants is compared, with the recorded
    arguments as given. None when there is no such call or no such record.
    """
    calls = [
        transition.action
        for item in getattr(plan, "states", ())
        if item.id == state
        for transition in item.transitions
        if isinstance(transition.action, Call)
    ]
    if len(calls) != 1:
        return None
    arguments = {}
    for binding in calls[0].arguments:
        if dependencies(binding.value):
            return None
        value = evaluate(binding.value, {}, {})
        if not value.known:
            return None
        arguments[binding.name] = value.value
    arguments = freeze(arguments)
    for event in history:
        if (
            event.request.tool == calls[0].tool
            and event.outcome.status is OutcomeStatus.SUCCESS
            and event.request.arguments == arguments
        ):
            return event.index
    return None


def failure_diagnostics(
    report: VerificationReport, policies=(), *, tools=None, plans=None, history=()
):
    """Planner-facing view of reported failures: what was not proved, and where.

    Each entry names the obligation, its human-readable rule when it is a policy,
    and the plan source location or historical call. ``tools`` and ``plans`` (by
    identifier) let a failed precondition be quoted as its author wrote it; when
    ``plans`` also holds the plan that makes a failed call, the precondition is
    restated over that call's arguments (``at_call``). With the session's
    ``history``, a policy failure located at a call that repeats a recorded one
    names that event (``repeats_event``). Entries that differ only in their
    generated line are merged. Proof statuses are unchanged by this view.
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
    historical = source_map.get("history_assertions", FrozenMap())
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
        past = historical.get(str(failure.line))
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
                if item.kind == "policy" and "source_state" in location:
                    repeated = _repeated_call(
                        (plans or {}).get(location.get("plan")),
                        location["source_state"],
                        history,
                    )
                    if repeated is not None:
                        entry["repeats_event"] = repeated
                        entry["explanation"] = REPEATED_CALL.format(event=repeated)
                owner = contracts.get(item.kind, {}).get(item.subject)
                if owner is not None:
                    entry["requires"] = expression_text(owner.contract.requires)
                    if item.kind == "tool_precondition" and "source_state" in location:
                        at_call = _precondition_at_call(
                            owner.contract.requires,
                            (plans or {}).get(location.get("plan")),
                            location["source_state"],
                            item.subject,
                        )
                        if at_call is not None and at_call != entry["requires"]:
                            entry["at_call"] = at_call
            key = freeze(entry)
            if key not in seen:
                seen.add(key)
                entries.append(key)
    return tuple(entries)
