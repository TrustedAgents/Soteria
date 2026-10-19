from dataclasses import replace

from test_airline_port import dataset  # noqa: F401
from test_verified_admission import StubRunner

from benchmarks.airline.data import load_cases
from benchmarks.airline.experiment import LIMITS, remaining_limits, run_attempt, totals
from soteria.agent.protocol import DecisionResponse, SelectAction, SubmitDecision
from soteria.guidance.rendering import estimate_tokens
from soteria.telemetry import AttemptMetrics, ModelCallKind, ModelCallUsage, TokenUsage, UsageSource


class ScriptedProvider:
    """Fixture decisions test the driver, never serve as real-model evidence."""

    def __init__(self, renderer, selected=()):
        self.renderer, self.selected = renderer, selected

    def decide(self, observation):
        prompt = self.renderer(observation)
        actions = self.renderer.session.retrieve(
            "actions", 100000, cursor=observation.guidance.cursor
        ).data["value"]
        action = actions[0]
        decision = (
            SubmitDecision(
                action["id"], action["arguments"]["current"]["reservation_id"] in self.selected
            )
            if "decision" in action
            else SelectAction(action["id"])
        )
        return DecisionResponse(
            decision, TokenUsage(estimate_tokens(prompt), 10, source=UsageSource.ESTIMATED)
        )


def test_phase_budgets_are_cumulative_and_missing_usage_never_resets_allowance():
    phase = AttemptMetrics(
        "phase",
        True,
        True,
        (ModelCallUsage(ModelCallKind.EXECUTION, TokenUsage(100, 20)),),
        blocks=1,
        retrievals=2,
        rejected_decisions=1,
    )
    remaining = remaining_limits(LIMITS, (phase,))
    assert remaining.turns == LIMITS.turns - 1
    assert remaining.model_tokens == LIMITS.model_tokens - 120
    assert remaining.retrievals == LIMITS.retrievals - 2
    assert remaining.blocked_calls == remaining.blocked_decisions == 2
    unknown = replace(phase, model_calls=(ModelCallUsage(ModelCallKind.EXECUTION, None),))
    assert remaining_limits(LIMITS, (unknown,)) is None


def test_failed_attempt_tokens_remain_in_efficiency_totals():
    call = ModelCallUsage(ModelCallKind.EXECUTION, TokenUsage(100, 20))
    success = AttemptMetrics("success", True, True, (call,))
    failed = AttemptMetrics("failure", False, True, (call, call))
    summary = totals((("compact", success), ("compact", failed)))["compact"]
    assert summary["attempts"] == 2 and summary["success_rate"] == 0.5
    assert summary["tokens_per_conformant_completion"] == 360


def test_paired_driver_uses_identical_runtime_and_counts_all_phases(dataset):  # noqa: F811
    case = next(case for case in load_cases(dataset) if case.id == "42")
    outcomes = []
    for layout in ("compact", "full_context"):
        metrics, row = run_attempt(
            case,
            dataset,
            layout,
            lambda renderer: ScriptedProvider(renderer, case.expected_cancellations),
            attempt_id=layout,
            dafny=StubRunner(),
            limits=replace(LIMITS, model_tokens=None),
        )
        assert metrics.completed and metrics.conformant, row["messages"]
        assert row["independent_audit"]["conformant"]
        assert row["task_context"] == case.context
        assert row["configuration"]["tools"]
        assert row["verification"][0]["bindings"] == case.context
        assert len(row["verification"]) == 8
        assert row["planning_calls"] == row["repair_calls"] == 0
        outcomes.append((metrics.tool_calls, metrics.blocks, row["grading"]))
    assert outcomes[0] == outcomes[1]


def test_phase_completion_without_original_task_changes_is_a_failed_attempt(dataset):  # noqa: F811
    case = next(case for case in load_cases(dataset) if case.id == "42")
    metrics, row = run_attempt(
        case, dataset, "compact", ScriptedProvider, attempt_id="denied", dafny=StubRunner()
    )
    assert not metrics.completed and metrics.conformant
    assert row["phase_sequence_completed"] and row["reason"] == "task_mismatch"
    assert len(metrics.model_calls) == 15


def test_attempt_turn_limit_is_not_restarted_for_each_phase(dataset):  # noqa: F811
    case = next(case for case in load_cases(dataset) if case.id == "42")
    metrics, row = run_attempt(
        case,
        dataset,
        "compact",
        ScriptedProvider,
        attempt_id="limited",
        dafny=StubRunner(),
        limits=replace(LIMITS, turns=9),
    )
    assert not metrics.completed and len(metrics.model_calls) == 9
    assert row["reason"] == "limit_or_missing_usage"
