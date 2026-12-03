"""Transactional frontier updates consume each actual event once."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

from soteria.guidance.machine import Configuration, Matches, PlanMachine, TrackingError
from soteria.language.plans import Terminal
from soteria.language.values import Value, fingerprint, freeze
from soteria.runtime.decisions import DecisionBinding, decision_binding_data
from soteria.runtime.events import Alignment, CallEvent, CallRequest, OutcomeStatus, event_data
from soteria.runtime.evidence import intersects as _intersects


class TrackingCoverage(str, Enum):
    EXACT = "exact"
    INCOMPLETE = "incomplete"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class DeferredAlignment:
    configuration: Configuration
    events: tuple[CallEvent | DecisionBinding, ...]


@dataclass(frozen=True, slots=True)
class FrontierState:
    revision: int
    configurations: tuple[Configuration, ...]
    deferred: tuple[DeferredAlignment, ...] = ()
    coverage: TrackingCoverage = TrackingCoverage.EXACT
    issue: str = ""


@dataclass(frozen=True, slots=True)
class PreparedCall:
    revision: int
    request: CallRequest
    matches: Matches


@dataclass(frozen=True, slots=True)
class Acceptance:
    configuration: Configuration
    output: Value


@dataclass(frozen=True, slots=True)
class CompletionCandidates:
    witnesses: tuple[Acceptance, ...]
    issues: tuple[str, ...]
    # Halting states, reported only when every tracked interpretation has halted.
    halted: tuple[str, ...] = ()
    # The interpretations that halted there, for an account of why.
    halted_configurations: tuple[Configuration, ...] = ()


class FrontierTracker:
    def __init__(
        self, machine: PlanMachine, arguments: object, *, history: tuple[CallEvent, ...] = ()
    ):
        self.machine = machine
        self._arguments = freeze(arguments)
        self._prior_history = tuple(history)
        self._progress: list[CallEvent | DecisionBinding] = []
        self._historical = ()
        self._historical_sources: set[str] = set()
        self._history: list[CallEvent] = []
        self._seen: dict[str, str] = {}
        self._seen_decisions: dict[str, str] = {}
        self._observation_resources: dict[str, tuple[str, ...]] = {}
        for event in history:
            self._record(event)
        self.state = FrontierState(0, machine.start(arguments))

    @property
    def history(self) -> tuple[CallEvent, ...]:
        return tuple(self._history)

    def prepare(self, request: CallRequest) -> PreparedCall:
        if request.id in self._seen or request.id in self._historical_sources:
            raise TrackingError(
                "duplicate_request", "A recorded call ID cannot be dispatched again"
            )
        if self.state.coverage == TrackingCoverage.EXACT and request.alignment == Alignment.AUTO:
            matches = self.machine.match(self.state.configurations, request.tool, request.arguments)
        else:
            matches = Matches((), ())
        return PreparedCall(self.state.revision, request, matches)

    def commit(self, prepared: PreparedCall, event: CallEvent) -> FrontierState:
        digest = fingerprint(event_data(event))
        if event.request.id in self._seen:
            if self._seen[event.request.id] != digest:
                raise TrackingError(
                    "conflicting_duplicate", "A callback changed an already recorded event"
                )
            return self.state
        if prepared.revision != self.state.revision or prepared.request != event.request:
            raise TrackingError(
                "stale_ticket", "Callback does not match its prepared frontier and request"
            )
        tool = self.machine.tools.get(event.request.tool)
        if tool is None:
            raise TrackingError("unknown_tool", "Callback tool is not declared")
        stale = {
            call_id
            for call_id, reads in self._observation_resources.items()
            if _intersects(tool.effects.writes, reads)
        }
        self._record(event)  # Actual effects remain recorded even if tracking fails below.
        self._progress.append(event)
        if self.state.coverage != TrackingCoverage.EXACT:
            self.state = replace(self.state, revision=self.state.revision + 1)
            return self.state
        try:
            frontier = self.state.configurations
            deferred = tuple(
                replace(item, events=item.events + (event,)) for item in self.state.deferred
            )
            if event.outcome.status == OutcomeStatus.INVALID:
                raise TrackingError("invalid_result", event.outcome.message)
            if (
                event.outcome.status == OutcomeStatus.SUCCESS
                and event.request.alignment == Alignment.AUTO
            ):
                matches = prepared.matches
                if matches.candidates:
                    frontier = tuple(
                        self.machine.advance(candidate, event.outcome.result, event.request.id)
                        for candidate in matches.candidates
                    )
                    deferred += tuple(
                        DeferredAlignment(config, (event,)) for config in matches.unresolved
                    )
                elif matches.unresolved:
                    # Keep all possible pre-event interpretations until historical evidence
                    # can decide whether this event was aligned or a deviation.
                    deferred += tuple(DeferredAlignment(config, (event,)) for config in frontier)
                    frontier = ()
            frontier = self.machine.close(self.machine.invalidate(frontier, stale))
            if len(frontier) + len(deferred) > self.machine.limit:
                raise TrackingError(
                    "limit", "Confirmed and unresolved configurations exceeded the frontier limit"
                )
            self.state = FrontierState(self.state.revision + 1, frontier, deferred)
        except Exception as exc:
            coverage = (
                TrackingCoverage.INCOMPLETE
                if isinstance(exc, TrackingError) and exc.code == "limit"
                else TrackingCoverage.ERROR
            )
            self.state = replace(
                self.state,
                revision=self.state.revision + 1,
                coverage=coverage,
                issue=f"{type(exc).__name__}: {exc}",
            )
        return self.state

    def acceptances(self) -> tuple[Acceptance, ...]:
        return self.completion().witnesses

    def record_decision(self, binding: DecisionBinding) -> FrontierState:
        """Reject invalid values transactionally; advance every established match."""
        if not isinstance(binding, DecisionBinding):
            raise TypeError("Expected an explicit DecisionBinding")
        digest = fingerprint(decision_binding_data(binding))
        if binding.id in self._seen_decisions:
            if self._seen_decisions[binding.id] != digest:
                raise TrackingError(
                    "conflicting_decision", "Decision ID was already recorded with different data"
                )
            return self.state
        if self.state.coverage != TrackingCoverage.EXACT:
            raise TrackingError("coverage", "Decision requires exact frontier coverage")
        matches = self.machine.match_decision(self.state.configurations, binding)
        if not matches.candidates:
            raise TrackingError("decision_alignment", "No enabled decision matches these arguments")
        self._seen_decisions[binding.id] = digest
        self._progress.append(binding)
        try:
            frontier = self.machine.close(
                tuple(
                    self.machine.advance_decision(candidate, binding)
                    for candidate in matches.candidates
                )
            )
            deferred = tuple(
                replace(item, events=item.events + (binding,)) for item in self.state.deferred
            ) + tuple(DeferredAlignment(config, (binding,)) for config in matches.unresolved)
            if len(frontier) + len(deferred) > self.machine.limit:
                raise TrackingError(
                    "limit", "Confirmed and unresolved configurations exceeded the frontier limit"
                )
            self.state = FrontierState(self.state.revision + 1, frontier, deferred)
        except Exception as exc:
            self.state = replace(
                self.state,
                revision=self.state.revision + 1,
                coverage=TrackingCoverage.INCOMPLETE
                if isinstance(exc, TrackingError) and exc.code == "limit"
                else TrackingCoverage.ERROR,
                issue=f"{type(exc).__name__}: {exc}",
            )
        return self.state

    def completion(self) -> CompletionCandidates:
        if self.state.coverage != TrackingCoverage.EXACT:
            return CompletionCandidates((), (self.state.issue or self.state.coverage.value,))
        witnesses = []
        issues = []
        halted, stopped = [], []
        for config in self.state.configurations:
            state = self.machine.states[config.state]
            if state.terminal == Terminal.HALT:
                halted.append(config.state)
                stopped.append(config)
            elif state.terminal == Terminal.ERROR:
                issues.append(f"{config.state}: integrity: {state.failure}")
            elif state.terminal == Terminal.ACCEPT:
                try:
                    witnesses.append(Acceptance(config, self.machine.accepted(config)))
                except TrackingError as exc:
                    issues.append(f"{config.state}: {exc.code}: {exc}")
        # A halt is established only when no interpretation can still proceed: an
        # alternative with remaining steps, an unresolved historical alignment, or
        # an integrity failure is a different outcome.
        everywhere = (
            bool(halted)
            and len(halted) == len(self.state.configurations)
            and not self.state.deferred
        )
        return CompletionCandidates(
            tuple(witnesses),
            tuple(issues),
            tuple(sorted(set(halted))) if everywhere else (),
            tuple(stopped) if everywhere else (),
        )

    def _record(self, event: CallEvent) -> None:
        if event.index != len(self._history) + 1 or event.request.id in self._seen:
            raise TrackingError(
                "event_order", "Events must have contiguous indices and unique call IDs"
            )
        tool = self.machine.tools.get(event.request.tool)
        if tool is None:
            raise TrackingError("unknown_tool", "History contains an undeclared tool")
        self._history.append(event)
        self._seen[event.request.id] = fingerprint(event_data(event))
        if event.outcome.status == OutcomeStatus.SUCCESS:
            self._observation_resources[event.request.id] = tool.effects.reads
