import pytest

from soteria.guidance.rendering import BudgetExceeded, GuidanceRenderer, TokenBudget, apply_guidance
from soteria.language.values import freeze


def view(state="1", size=10, count=1):
    return freeze(
        {
            "state": state,
            "coverage": "exact",
            "pending": False,
            "finish_allowed": False,
            "proof_applicable": True,
            "actions": tuple(
                {"id": f"a{i}", "tool": "app.send", "arguments": {"body": "x" * size}}
                for i in range(count)
            ),
            "unresolved": (),
            "checks": (),
            "needs_expansion": False,
        }
    )


def test_exact_snapshot_and_delta_reconstruction_with_supplied_counter():
    renderer = GuidanceRenderer("session")
    budget = TokenBudget(10000, len)
    first = renderer.render(view(), budget)
    base = apply_guidance(None, first)
    second = renderer.render(view("2"), budget, first.cursor)
    assert second.data["kind"] == "delta"
    assert apply_guidance(base, second, first.cursor) == view("2")
    assert second.tokens == len(second.text) < first.tokens
    with pytest.raises(ValueError, match="cursor"):
        apply_guidance(base, second, "wrong")


def test_large_arguments_use_explicit_references_without_exceeding_budget():
    renderer = GuidanceRenderer("session")
    result = renderer.render(view(size=10000), TokenBudget(400, len))
    assert result.tokens <= 400
    shown = apply_guidance(None, result)
    assert shown["needs_expansion"]
    assert shown["actions"][0]["arguments_ref"] == "a0"
    assert "arguments" not in shown["actions"][0]


def test_many_alternatives_request_expansion_instead_of_silently_dropping_paths():
    result = GuidanceRenderer("session").render(view(count=500), TokenBudget(400, len))
    shown = apply_guidance(None, result)
    assert shown["action_count"] == 500 and shown["actions_ref"] == "actions"
    assert shown["needs_expansion"] and result.tokens <= 400


def test_tiny_budgets_fail_explicitly_and_evicted_cursors_get_fresh_snapshots():
    renderer = GuidanceRenderer("session", history_limit=1)
    with pytest.raises(BudgetExceeded) as caught:
        renderer.render(view(), TokenBudget(1, len))
    assert caught.value.minimum > 1
    first = renderer.render(view(), TokenBudget())
    renderer.render(view("2"), TokenBudget())
    third = renderer.render(view("3"), TokenBudget(), first.cursor)
    assert third.data["kind"] == "snapshot"
    assert apply_guidance(None, third) == view("3")


def test_different_budget_layouts_have_distinct_cursors_and_patch_correctly():
    renderer = GuidanceRenderer("session")
    full = view(size=10000)
    first = renderer.render(full, TokenBudget(400, len))
    compact = apply_guidance(None, first)
    second = renderer.render(full, TokenBudget(20000, len), first.cursor)
    assert second.cursor != first.cursor
    assert apply_guidance(compact, second, first.cursor) == full


def test_delta_equality_preserves_distinct_boolean_and_integer_values():
    renderer = GuidanceRenderer("session")
    first_view = freeze({**dict(view()), "extra": True})
    next_view = freeze({**dict(view()), "extra": 1})
    first = renderer.render(first_view, TokenBudget())
    second = renderer.render(next_view, TokenBudget(), first.cursor)
    assert apply_guidance(first_view, second, first.cursor) == next_view
