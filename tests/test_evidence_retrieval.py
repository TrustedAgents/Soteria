import pytest

from soteria.guidance.rendering import BudgetExceeded, TokenBudget
from soteria.guidance.retrieval import retrieve_value
from soteria.language.values import freeze


def test_retrieve_only_the_requested_nested_field():
    original = freeze({"rows": [{"id": 7, "irrelevant": "x" * 10000}]})
    result = retrieve_value("event:one", original, TokenBudget(100), path=("rows", 0, "id"))
    assert result.data["value"] == 7 and result.data["complete"]
    assert "irrelevant" not in result.text


def test_large_values_request_expansion_and_explicit_pages_reconstruct_them():
    value = "abcdefgh" * 1000
    summary = retrieve_value("long", value, TokenBudget(200, len))
    assert summary.data["needs_expansion"] and "value" not in summary.data
    pages = [
        retrieve_value("long", value, TokenBudget(1000, len), offset=i, limit=500)
        for i in range(0, len(value), 500)
    ]
    assert "".join(page.data["value"] for page in pages) == value
    assert all(page.tokens <= 1000 and not page.data["complete"] for page in pages)
    assert pages[-1].data["next_offset"] is None
    oversized = retrieve_value("long", value, TokenBudget(200, len), offset=500, limit=7000)
    assert oversized.data["needs_expansion"]
    assert "next_offset" not in oversized.data  # No undelivered page may be skipped.


def test_record_pages_preserve_keys_and_sequences_preserve_occurrences():
    record = retrieve_value("record", {"a": 1, "b": 2}, TokenBudget(), offset=1, limit=1)
    assert record.data["value"] == freeze({"b": 2})
    sequence = retrieve_value("sequence", (7, 7, 7), TokenBudget(), offset=1, limit=2)
    assert sequence.data["value"] == (7, 7)
    assert sequence.data["offset"] == 1 and sequence.data["total"] == 3


@pytest.mark.parametrize("path", [("absent",), ("rows", -1), ("rows", True)])
def test_invalid_evidence_paths_do_not_guess(path):
    with pytest.raises((ValueError, KeyError)):
        retrieve_value("data", {"rows": [7]}, TokenBudget(), path=path)


def test_tiny_budgets_and_invalid_pages_are_explicit_errors():
    with pytest.raises(BudgetExceeded):
        retrieve_value("data", "large", TokenBudget(1, len))
    with pytest.raises(ValueError):
        retrieve_value("data", [1], TokenBudget(), offset=2, limit=1)
