import pytest

from soteria.telemetry import (
    AttemptMetrics,
    ModelCallKind,
    ModelCallUsage,
    TokenUsage,
    UsageSource,
    summarize,
)


def call(input_tokens, output_tokens, kind=ModelCallKind.EXECUTION, **kwargs):
    return ModelCallUsage(kind, TokenUsage(input_tokens, output_tokens, **kwargs))


def test_tokens_from_failures_planning_and_repairs_are_charged_to_the_whole_run():
    attempts = (
        AttemptMetrics(
            "successful",
            True,
            True,
            (
                call(100, 20, ModelCallKind.PLANNING),
                call(80, 10),
                call(60, 10, ModelCallKind.REPAIR),
            ),
        ),
        AttemptMetrics("failed", False, True, (call(200, 30),)),
        AttemptMetrics("unsafe", True, False, (call(50, 5),), violations=1),
    )
    report = summarize(attempts)
    assert report.completed_conformant == 1
    assert report.success_rate == 1 / 3
    assert report.tokens_per_conformant_completion == 565
    assert report.attempt_tokens == (280, 230, 55)
    assert report.model_calls == 5


def test_cached_input_is_not_double_counted_and_zero_successes_have_no_efficiency_ratio():
    usage = call(100, 20, cached_input_tokens=70)
    success = summarize((AttemptMetrics("one", True, True, (usage,)),))
    assert success.cached_input_tokens == 70
    assert success.tokens_per_conformant_completion == 120
    assert (
        summarize(
            (AttemptMetrics("failed", False, True, (usage,)),)
        ).tokens_per_conformant_completion
        is None
    )
    assert summarize(()).tokens_per_conformant_completion is None


def test_missing_usage_prevents_false_efficiency_claims():
    report = summarize(
        (
            AttemptMetrics(
                "one",
                True,
                True,
                (
                    call(10, 2),
                    ModelCallUsage(ModelCallKind.REPAIR, None),
                ),
            ),
        )
    )
    assert report.missing_usage_calls == 1
    assert report.attempt_tokens == (None,)
    assert report.tokens_per_conformant_completion is None


def test_estimated_and_reported_tokens_are_distinct_and_cannot_form_one_ratio():
    estimated = call(10, 2, source=UsageSource.ESTIMATED)
    report = summarize((AttemptMetrics("one", True, True, (estimated, call(10, 2))),))
    assert len(report.sources) == 2
    assert report.tokens_per_conformant_completion is None
    estimates = summarize((AttemptMetrics("one", True, True, (estimated,)),))
    assert estimates.sources == (UsageSource.ESTIMATED,)
    assert estimates.tokens_per_conformant_completion == 12


def test_invalid_or_duplicate_accounting_is_rejected():
    with pytest.raises(ValueError):
        TokenUsage(10, 2, cached_input_tokens=11)
    with pytest.raises(ValueError):
        TokenUsage(True, 0)
    with pytest.raises(ValueError):
        AttemptMetrics("bad", True, True, violations=1)
    attempt = AttemptMetrics("same", True, True)
    with pytest.raises(ValueError, match="twice"):
        summarize((attempt, attempt))
