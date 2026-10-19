"""Token and outcome accounting across every attempted task, including failures."""

from dataclasses import dataclass
from enum import Enum


class UsageSource(str, Enum):
    REPORTED = "reported"
    ESTIMATED = "estimated"


class ModelCallKind(str, Enum):
    PLANNING = "planning"
    EXECUTION = "execution"
    REPAIR = "repair"


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    source: UsageSource = UsageSource.REPORTED

    def __post_init__(self):
        for value in (self.input_tokens, self.output_tokens, self.cached_input_tokens):
            if type(value) is not int or value < 0:
                raise ValueError("Token counts must be nonnegative integers")
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError("Cached input is a subset of total input tokens")
        if not isinstance(self.source, UsageSource):
            raise TypeError("Token usage needs an explicit supported measurement source")

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class ModelCallUsage:
    kind: ModelCallKind
    usage: TokenUsage | None  # Missing accounting must not silently become zero.

    def __post_init__(self):
        if not isinstance(self.kind, ModelCallKind):
            raise TypeError("Model call kind must be explicit")
        if self.usage is not None and not isinstance(self.usage, TokenUsage):
            raise TypeError("Use TokenUsage or None for unavailable accounting")


@dataclass(frozen=True, slots=True)
class AttemptMetrics:
    id: str
    completed: bool
    conformant: bool
    model_calls: tuple[ModelCallUsage, ...] = ()
    tool_calls: int = 0
    blocks: int = 0
    violations: int = 0
    retrievals: int = 0
    peak_frontier: int = 0
    incomplete_coverage_events: int = 0
    rejected_decisions: int = 0

    def __post_init__(self):
        if type(self.id) is not str or not self.id:
            raise ValueError("Every attempted task needs a stable identity")
        if type(self.completed) is not bool or type(self.conformant) is not bool:
            raise TypeError("Completion and conformance are separate boolean outcomes")
        calls = tuple(self.model_calls)
        if any(not isinstance(call, ModelCallUsage) for call in calls):
            raise TypeError("Every model call needs an accounting record")
        object.__setattr__(self, "model_calls", calls)
        for name in (
            "tool_calls",
            "blocks",
            "violations",
            "retrievals",
            "peak_frontier",
            "incomplete_coverage_events",
            "rejected_decisions",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.conformant and self.violations:
            raise ValueError("An attempt with actual violations cannot be labeled conformant")


@dataclass(frozen=True, slots=True)
class EfficiencySummary:
    attempts: int
    completed_conformant: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    model_calls: int
    missing_usage_calls: int
    sources: tuple[UsageSource, ...]
    # Per-attempt known totals; None indicates incomplete usage coverage.
    attempt_tokens: tuple[int | None, ...]

    @property
    def success_rate(self) -> float:
        return self.completed_conformant / self.attempts if self.attempts else 0.0

    @property
    def tokens_per_conformant_completion(self) -> float | None:
        if not self.completed_conformant or self.missing_usage_calls or len(self.sources) > 1:
            return None
        return (self.input_tokens + self.output_tokens) / self.completed_conformant


def summarize(attempts: tuple[AttemptMetrics, ...]) -> EfficiencySummary:
    attempts = tuple(attempts)
    if len({attempt.id for attempt in attempts}) != len(attempts):
        raise ValueError("Task attempts must not be counted twice")
    calls = tuple(call for attempt in attempts for call in attempt.model_calls)
    usage = tuple(call.usage for call in calls if call.usage is not None)
    return EfficiencySummary(
        len(attempts),
        sum(attempt.completed and attempt.conformant for attempt in attempts),
        sum(item.input_tokens for item in usage),
        sum(item.output_tokens for item in usage),
        sum(item.cached_input_tokens for item in usage),
        len(calls),
        sum(call.usage is None for call in calls),
        tuple(sorted({item.source for item in usage}, key=lambda source: source.value)),
        tuple(
            None
            if any(call.usage is None for call in attempt.model_calls)
            else sum(call.usage.total for call in attempt.model_calls)
            for attempt in attempts
        ),
    )
