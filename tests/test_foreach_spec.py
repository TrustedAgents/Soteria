"""Tests for foreach–spec interaction in the verifier.

Verifies that:
  1. ForAll over a foreach call + Exists over another foreach call: PASS
  2. ForAll over a foreach call + Exists only finds a direct call: FAIL
     (the universal quantifier over foreach elements cannot be satisfied
      by a single direct call's argument)
  3. ForAll over a direct call + Exists over a direct call: PASS (baseline)
  4. ForAll over a direct call + Exists over a foreach call: PASS
  5. ForAll over a foreach call + Exists(happens_before only, direct): PASS
     (happens_before doesn't need per-element matching — a single direct
      call that precedes the foreach transition satisfies it)

Uses simple toy tools — no tau2 or benchmark domain required.
"""
from __future__ import annotations

import pytest

from soteria.plan.plan import Plan
from soteria.utils.compile import ToolRegistry, PlanRegistry, tool_def_from_callable
from soteria.verify import (
    Verifier, ForAll, Exists, And,
    call, happens_before, formula, input_of,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tools():
    """ToolRegistry with lookup and process tools."""
    tr = ToolRegistry()

    def lookup(id: str) -> str:
        """Look up details by id."""
        return ""

    def process(id: str) -> bool:
        """Process an item by id."""
        return True

    tool_def_from_callable(lookup, tr, pre="id != ''", post="true")
    tool_def_from_callable(process, tr, pre="id != ''", post="true")
    return tr


@pytest.fixture(scope="module")
def pr():
    return PlanRegistry()


def compile_one(text: str, tr: ToolRegistry, plan_registry: PlanRegistry) -> Plan:
    # Legacy brace-DSL test fixtures — use the compat parser until migrated.
    plans = Plan._parse_legacy_dsl_for_tests(text, tr, plan_registry)
    return list(plans.values())[0]


def _lookup_before_process_with_id_match():
    """Spec: for every process(id), there must be a prior lookup(id) with the same id."""
    c_proc = call("c_proc", "process")
    c_look = call("c_look", "lookup")
    return ForAll(c_proc,
        desc="lookup must happen before process with matching id",
        fix="Call lookup before process with the same id.",
        body=Exists(c_look, body=And(
            happens_before(c_look, c_proc),
            formula(lambda x, y: x == y,
                    input_of(c_look, "id"),
                    input_of(c_proc, "id"),
                    name="id_match"),
        ), fix="Add a lookup call with matching id before process.",
        ))


def _lookup_before_process_happens_before_only():
    """Spec: for every process call, SOME lookup must have happened before (no id match)."""
    c_proc = call("c_proc", "process")
    c_look = call("c_look", "lookup")
    return ForAll(c_proc,
        desc="lookup must happen before process",
        fix="Call lookup before process.",
        body=Exists(c_look, body=happens_before(c_look, c_proc),
                    fix="Add a lookup call before process.",
        ))


# ===========================================================================
# Test cases
# ===========================================================================

class TestForeachSpecInteraction:
    """Verify foreach-aware spec checking."""

    def test_both_foreach_passes(self, tools, pr):
        """ForAll(foreach process) + Exists(foreach lookup) with id match → PASS."""
        plan = compile_one("""
        plan p {
            inputs {
                items: list[str] = make_seq('a', 'b')
            }
            load {
                seq_len(items) >= 1 => {
                    foreach item in items {
                        call lookup(item)
                    }
                    details = $__foreach_results__
                    goto do_process
                }
                otherwise => { goto done }
            }
            do_process {
                seq_len(items) >= 1 => {
                    foreach item in items {
                        call process(item)
                    }
                    results = $__foreach_results__
                    goto done
                }
                otherwise => { goto done }
            }
            accepting done
        }
        """, tools, pr)
        spec = _lookup_before_process_with_id_match()
        verifier = Verifier(plan)
        ok, msg, _ = verifier.check(spec)
        assert ok, f"Expected PASS but got: {msg}"

    def test_foreach_process_direct_lookup_with_id_match_fails(self, tools, pr):
        """ForAll(foreach process) + Exists(direct lookup) with id match → FAIL.

        The formula becomes ∀ k. items[k] == single_id, which is false
        for lists with elements != single_id.
        """
        plan = compile_one("""
        plan p {
            inputs {
                items: list[str] = make_seq('a', 'b')
                single_id: str = 'a'
            }
            load_one {
                {
                    call lookup(single_id)
                    detail = $__result__
                    goto do_process
                }
            }
            do_process {
                seq_len(items) >= 1 => {
                    foreach item in items {
                        call process(item)
                    }
                    results = $__foreach_results__
                    goto done
                }
                otherwise => { goto done }
            }
            accepting done
        }
        """, tools, pr)
        spec = _lookup_before_process_with_id_match()
        verifier = Verifier(plan)
        ok, msg, _ = verifier.check(spec)
        assert not ok, "Expected FAIL: direct lookup cannot match all foreach process elements"

    def test_both_direct_passes(self, tools, pr):
        """ForAll(direct process) + Exists(direct lookup) → PASS."""
        plan = compile_one("""
        plan p {
            inputs {
                id: str = 'x'
            }
            load {
                {
                    call lookup(id)
                    detail = $__result__
                    goto do_process
                }
            }
            do_process {
                {
                    call process(id)
                    result = $__result__
                    goto done
                }
            }
            accepting done
        }
        """, tools, pr)
        spec = _lookup_before_process_with_id_match()
        verifier = Verifier(plan)
        ok, msg, _ = verifier.check(spec)
        assert ok, f"Expected PASS but got: {msg}"

    def test_direct_process_foreach_lookup_passes(self, tools, pr):
        """ForAll(direct process) + Exists(foreach lookup) → PASS."""
        plan = compile_one("""
        plan p {
            inputs {
                items: list[str] = make_seq('a', 'b')
                target: str = 'a'
            }
            load_all {
                seq_len(items) >= 1 => {
                    foreach item in items {
                        call lookup(item)
                    }
                    details = $__foreach_results__
                    goto do_one
                }
                otherwise => { goto done }
            }
            do_one {
                {
                    call process(target)
                    result = $__result__
                    goto done
                }
            }
            accepting done
        }
        """, tools, pr)
        spec = _lookup_before_process_with_id_match()
        verifier = Verifier(plan)
        ok, msg, _ = verifier.check(spec)
        assert ok, f"Expected PASS but got: {msg}"

    def test_foreach_process_direct_lookup_happens_before_only_passes(self, tools, pr):
        """ForAll(foreach process) + Exists(direct lookup) with happens_before only → PASS.

        A single direct lookup that precedes the foreach transition
        satisfies happens_before for all elements — no per-element
        matching needed.
        """
        plan = compile_one("""
        plan p {
            inputs {
                items: list[str] = make_seq('a', 'b')
                setup_id: str = 'setup'
            }
            setup {
                {
                    call lookup(setup_id)
                    detail = $__result__
                    goto do_process
                }
            }
            do_process {
                seq_len(items) >= 1 => {
                    foreach item in items {
                        call process(item)
                    }
                    results = $__foreach_results__
                    goto done
                }
                otherwise => { goto done }
            }
            accepting done
        }
        """, tools, pr)
        spec = _lookup_before_process_happens_before_only()
        verifier = Verifier(plan)
        ok, msg, _ = verifier.check(spec)
        assert ok, f"Expected PASS (happens_before only, no id match) but got: {msg}"
