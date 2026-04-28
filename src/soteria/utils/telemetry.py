"""Telemetry data structures for tracking metrics across Soteria components.

All metric collection flows through these dataclasses. Individual subsystems
(planner, executor, verifier, baselines) populate fields; the runner
serialises via ``Telemetry.to_dict()`` into the result JSON.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Timer utility
# ---------------------------------------------------------------------------

class Timer:
    """Lightweight wall-clock timer with context-manager and lap support.

    Usage::

        t = Timer()                    # auto-starts
        t.lap("phase_a")              # record a named checkpoint
        t.lap("phase_b")
        print(t.elapsed)              # total elapsed since start
        print(t.laps)                 # {"phase_a": 0.12, "phase_b": 0.34}

        with Timer() as t:            # context manager
            do_work()
        print(t.elapsed)

        t = Timer(start=False)        # deferred start
        t.start()
        t.stop()
    """

    def __init__(self, *, start: bool = True) -> None:
        self._t0: float | None = None
        self._stopped: float | None = None
        self._lap_t: float | None = None
        self.laps: dict[str, float] = {}
        if start:
            self.start()

    def start(self) -> Timer:
        self._t0 = time.monotonic()
        self._lap_t = self._t0
        self._stopped = None
        return self

    def stop(self) -> float:
        if self._t0 is None:
            return 0.0
        self._stopped = time.monotonic()
        return self.elapsed

    def lap(self, name: str) -> float:
        """Record a named lap time (delta since last lap or start)."""
        now = time.monotonic()
        delta = now - (self._lap_t or now)
        self.laps[name] = delta
        self._lap_t = now
        return delta

    @property
    def elapsed(self) -> float:
        if self._t0 is None:
            return 0.0
        end = self._stopped if self._stopped is not None else time.monotonic()
        return end - self._t0

    def __enter__(self) -> Timer:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# Verification detail
# ---------------------------------------------------------------------------

@dataclass
class VerificationDetail:
    """Metrics for a single verification call (Dafny or Z3)."""
    duration_s: float = 0.0
    passed: bool = False
    num_errors: int = 0
    backend: str = ""
    num_states: int = 0
    num_transitions: int = 0

    def to_dict(self) -> dict:
        return {
            "duration_s": self.duration_s,
            "passed": self.passed,
            "num_errors": self.num_errors,
            "backend": self.backend,
            "num_states": self.num_states,
            "num_transitions": self.num_transitions,
        }


@dataclass
class VerificationMetrics:
    """Aggregate verification metrics for one planning phase."""
    calls: list[VerificationDetail] = field(default_factory=list)
    total_time_s: float = 0.0

    def to_dict(self) -> dict:
        durations = [c.duration_s for c in self.calls]
        return {
            "calls": [c.to_dict() for c in self.calls],
            "total_time_s": self.total_time_s,
            "count": len(self.calls),
            "min_s": min(durations) if durations else 0.0,
            "max_s": max(durations) if durations else 0.0,
            "mean_s": (sum(durations) / len(durations)) if durations else 0.0,
        }


# ---------------------------------------------------------------------------
# Plan generation milestones
# ---------------------------------------------------------------------------

@dataclass
class PlannerAttemptMetrics:
    """Per-attempt token usage and outcome for a single planner retry."""
    attempt: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    compiled: bool = False
    verified: bool = False
    error_category: str = ""

    def to_dict(self) -> dict:
        d: dict = {
            "attempt": self.attempt,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "compiled": self.compiled,
            "verified": self.verified,
        }
        if self.error_category:
            d["error_category"] = self.error_category
        return d


@dataclass
class PlanMilestones:
    """Timing milestones during plan generation retry loop.

    All times are relative to the start of the planning phase.
    Token counts are cumulative up to the milestone point.
    ``per_attempt`` records the per-retry token usage and outcome.
    """
    time_to_first_compiled_s: float | None = None
    first_compiled_input_tokens: int = 0
    first_compiled_output_tokens: int = 0
    first_compiled_attempt: int = 0
    time_to_first_verified_s: float | None = None
    first_verified_input_tokens: int = 0
    first_verified_output_tokens: int = 0
    first_verified_attempt: int = 0
    total_generation_time_s: float = 0.0
    per_attempt: list[PlannerAttemptMetrics] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "time_to_first_compiled_s": self.time_to_first_compiled_s,
            "first_compiled_input_tokens": self.first_compiled_input_tokens,
            "first_compiled_output_tokens": self.first_compiled_output_tokens,
            "first_compiled_attempt": self.first_compiled_attempt,
            "time_to_first_verified_s": self.time_to_first_verified_s,
            "first_verified_input_tokens": self.first_verified_input_tokens,
            "first_verified_output_tokens": self.first_verified_output_tokens,
            "first_verified_attempt": self.first_verified_attempt,
            "total_generation_time_s": self.total_generation_time_s,
            "per_attempt": [a.to_dict() for a in self.per_attempt],
        }


# ---------------------------------------------------------------------------
# Per-turn telemetry
# ---------------------------------------------------------------------------

@dataclass
class TurnTelemetry:
    """Per-conversational-turn telemetry snapshot.

    Captured once per sub-goal before accumulation into totals.
    """
    turn_index: int = 0
    subgoal: str = ""
    planner_input_tokens: int = 0
    planner_output_tokens: int = 0
    executor_input_tokens: int = 0
    executor_output_tokens: int = 0
    plan_generation_time_s: float = 0.0
    plan_milestones: PlanMilestones = field(default_factory=PlanMilestones)
    verification: VerificationMetrics = field(default_factory=VerificationMetrics)
    executor_step_times_s: list[float] = field(default_factory=list)
    planner_attempts: int = 0
    executor_retries: int = 0
    wall_clock_time_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "turn_index": self.turn_index,
            "subgoal": self.subgoal,
            "planner_input_tokens": self.planner_input_tokens,
            "planner_output_tokens": self.planner_output_tokens,
            "executor_input_tokens": self.executor_input_tokens,
            "executor_output_tokens": self.executor_output_tokens,
            "plan_generation_time_s": self.plan_generation_time_s,
            "plan_milestones": self.plan_milestones.to_dict(),
            "verification": self.verification.to_dict(),
            "executor_step_times_s": self.executor_step_times_s,
            "executor_total_time_s": sum(self.executor_step_times_s),
            "executor_num_steps": len(self.executor_step_times_s),
            "planner_attempts": self.planner_attempts,
            "executor_retries": self.executor_retries,
            "wall_clock_time_s": self.wall_clock_time_s,
        }


# ---------------------------------------------------------------------------
# Top-level telemetry
# ---------------------------------------------------------------------------

@dataclass
class Telemetry:
    """Telemetry data collected during an agent loop run."""

    # -- Decomposer --
    decomposer_time_s: float = 0.0
    decomposer_input_tokens: int = 0
    decomposer_output_tokens: int = 0
    decomposer_attempts: int = 0

    # -- Planner --
    plan_generation_time_s: float = 0.0
    plan_verification_time_s: float = 0.0
    planner_input_tokens: int = 0
    planner_output_tokens: int = 0
    planner_attempts: int = 0

    # -- Executor --
    executor_step_times_s: list[float] = field(default_factory=list)
    executor_input_tokens: int = 0
    executor_output_tokens: int = 0
    executor_retries: int = 0

    # -- Per-turn granularity --
    per_turn: list[TurnTelemetry] = field(default_factory=list)

    # -- Plan generation milestones (for latest sub-goal) --
    plan_milestones: PlanMilestones = field(default_factory=PlanMilestones)

    # -- Verification detail (for latest sub-goal) --
    verification: VerificationMetrics = field(default_factory=VerificationMetrics)

    # -- End-to-end wall clock --
    total_wall_clock_s: float = 0.0

    # -- System prompt token estimate (counted once) --
    system_prompt_tokens: int = 0

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dictionary of all telemetry fields."""
        return {
            "decomposer_time_s": self.decomposer_time_s,
            "decomposer_input_tokens": self.decomposer_input_tokens,
            "decomposer_output_tokens": self.decomposer_output_tokens,
            "decomposer_attempts": self.decomposer_attempts,
            "plan_generation_time_s": self.plan_generation_time_s,
            "plan_verification_time_s": self.plan_verification_time_s,
            "executor_step_times_s": self.executor_step_times_s,
            "executor_total_time_s": sum(self.executor_step_times_s),
            "executor_num_steps": len(self.executor_step_times_s),
            "planner_input_tokens": self.planner_input_tokens,
            "planner_output_tokens": self.planner_output_tokens,
            "executor_input_tokens": self.executor_input_tokens,
            "executor_output_tokens": self.executor_output_tokens,
            "total_input_tokens": (self.decomposer_input_tokens
                                   + self.planner_input_tokens
                                   + self.executor_input_tokens),
            "total_output_tokens": (self.decomposer_output_tokens
                                    + self.planner_output_tokens
                                    + self.executor_output_tokens),
            "planner_attempts": self.planner_attempts,
            "executor_retries": self.executor_retries,
            # Per-turn granularity
            "per_turn": [t.to_dict() for t in self.per_turn],
            # Plan generation milestones
            "plan_milestones": self.plan_milestones.to_dict(),
            # Verification detail
            "verification": self.verification.to_dict(),
            # End-to-end
            "total_wall_clock_s": self.total_wall_clock_s,
            "system_prompt_tokens": self.system_prompt_tokens,
        }

    def accumulate(self, other: Telemetry) -> None:
        """Merge *other* into this telemetry by summing counters and extending lists."""
        self.decomposer_time_s += other.decomposer_time_s
        self.decomposer_input_tokens += other.decomposer_input_tokens
        self.decomposer_output_tokens += other.decomposer_output_tokens
        self.decomposer_attempts += other.decomposer_attempts
        self.plan_generation_time_s += other.plan_generation_time_s
        self.plan_verification_time_s += other.plan_verification_time_s
        self.executor_step_times_s.extend(other.executor_step_times_s)
        self.planner_input_tokens += other.planner_input_tokens
        self.planner_output_tokens += other.planner_output_tokens
        self.executor_input_tokens += other.executor_input_tokens
        self.executor_output_tokens += other.executor_output_tokens
        self.planner_attempts += other.planner_attempts
        self.executor_retries += other.executor_retries
        self.per_turn.extend(other.per_turn)
        self.verification.calls.extend(other.verification.calls)
        self.verification.total_time_s += other.verification.total_time_s
        self.plan_milestones = PlanMilestones(
            time_to_first_compiled_s=other.plan_milestones.time_to_first_compiled_s,
            first_compiled_input_tokens=other.plan_milestones.first_compiled_input_tokens,
            first_compiled_output_tokens=other.plan_milestones.first_compiled_output_tokens,
            first_compiled_attempt=other.plan_milestones.first_compiled_attempt,
            time_to_first_verified_s=other.plan_milestones.time_to_first_verified_s,
            first_verified_input_tokens=other.plan_milestones.first_verified_input_tokens,
            first_verified_output_tokens=other.plan_milestones.first_verified_output_tokens,
            first_verified_attempt=other.plan_milestones.first_verified_attempt,
            total_generation_time_s=other.plan_milestones.total_generation_time_s,
            per_attempt=list(other.plan_milestones.per_attempt),
        )

    def snapshot_turn(self, turn_index: int, subgoal: str = "",
                      wall_clock_time_s: float = 0.0) -> TurnTelemetry:
        """Capture a per-turn snapshot of current telemetry and append it."""
        turn = TurnTelemetry(
            turn_index=turn_index,
            subgoal=subgoal,
            planner_input_tokens=self.planner_input_tokens,
            planner_output_tokens=self.planner_output_tokens,
            executor_input_tokens=self.executor_input_tokens,
            executor_output_tokens=self.executor_output_tokens,
            plan_generation_time_s=self.plan_generation_time_s,
            plan_milestones=PlanMilestones(
                time_to_first_compiled_s=self.plan_milestones.time_to_first_compiled_s,
                first_compiled_input_tokens=self.plan_milestones.first_compiled_input_tokens,
                first_compiled_output_tokens=self.plan_milestones.first_compiled_output_tokens,
                first_compiled_attempt=self.plan_milestones.first_compiled_attempt,
                time_to_first_verified_s=self.plan_milestones.time_to_first_verified_s,
                first_verified_input_tokens=self.plan_milestones.first_verified_input_tokens,
                first_verified_output_tokens=self.plan_milestones.first_verified_output_tokens,
                first_verified_attempt=self.plan_milestones.first_verified_attempt,
                total_generation_time_s=self.plan_milestones.total_generation_time_s,
                per_attempt=list(self.plan_milestones.per_attempt),
            ),
            verification=VerificationMetrics(
                calls=list(self.verification.calls),
                total_time_s=self.verification.total_time_s,
            ),
            executor_step_times_s=list(self.executor_step_times_s),
            planner_attempts=self.planner_attempts,
            executor_retries=self.executor_retries,
            wall_clock_time_s=wall_clock_time_s,
        )
        self.per_turn.append(turn)
        return turn

    def to_json(self, **kwargs) -> str:
        """Serialise telemetry to a JSON string."""
        return json.dumps(self.to_dict(), **kwargs)
