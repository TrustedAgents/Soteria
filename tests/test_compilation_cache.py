from dataclasses import replace

import pytest
from test_execution import PLAN, TASK, TOOL, configuration, session

from soteria.language.cache import CompilationCache
from soteria.verification.dafny.expressions import TranslationError
from soteria.verification.dafny.plans import generate_plan


def test_compilation_reuses_exact_content_and_evicts_with_a_bound():
    cache = CompilationCache(configuration(), size=1)
    first = cache.compile(PLAN)
    assert cache.compile(replace(PLAN)) is first
    changed = replace(PLAN, id="app.changed")
    assert cache.compile(changed) is not first
    assert cache.compile(PLAN) is not first
    uncached = CompilationCache(configuration(), size=0)
    assert uncached.compile(PLAN) is not uncached.compile(PLAN)


def test_configuration_changes_without_version_changes_cannot_reuse_compilation():
    original = configuration()
    changed = configuration(replace(TOOL, description="Changed semantics boundary"))
    assert original.fingerprint != changed.fingerprint
    cache = CompilationCache(original)
    with pytest.raises(TranslationError, match="different configuration"):
        generate_plan(changed, PLAN, TASK.id, {}, compilation_cache=cache)


def test_session_admission_and_verifier_share_the_same_compilation_cache():
    run = session(configuration())
    compiled = run.compilation
    assert run._verification.compilation.compile(PLAN) is compiled
    run.install_unverified_plan(PLAN, {})
    assert run.compilation is compiled
    assert run.frontier.revision == 0  # Reusing structure never reuses progress.
