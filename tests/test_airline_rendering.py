from types import SimpleNamespace as NS

from benchmarks.airline.rendering import PromptRenderer
from soteria.guidance.rendering import estimate_tokens
from soteria.language.values import dumps, freeze, loads


def observation(reference, text):
    return NS(
        view=freeze({"actions": ()}),
        feedback=NS(
            data=freeze(
                {
                    "ref": reference,
                    "path": (),
                    "value": text,
                    "complete": True,
                    "needs_expansion": False,
                }
            )
        ),
    )


def test_requested_pages_are_retained_without_duplicating_current_feedback():
    renderer = PromptRenderer(NS(context={"brief": "Task"}), "compact")
    renderer(observation("first", "First evidence"))
    prompt = loads(renderer(observation("second", "Second evidence")))
    assert prompt["feedback"]["ref"] == "second"
    assert [page["ref"] for page in prompt["retained_evidence"]] == ["first"]
    assert prompt["evicted_evidence"] == ()
    renderer.phase(NS(id="next"), {})
    assert not renderer.pages


def test_cache_eviction_is_explicit_and_never_changes_full_internal_evidence():
    session = NS(context={"brief": "Task"}, evidence="e" * 2000)
    renderer = PromptRenderer(session, "compact", evidence_tokens=80)
    renderer(observation("first", "x" * 100))
    prompt = loads(renderer(observation("second", "y" * 100)))
    assert prompt["evicted_evidence"][0]["ref"] == "first"
    assert estimate_tokens(dumps(freeze(tuple(renderer.pages.values())))) <= 80
    assert session.evidence == "e" * 2000
