"""Unit tests for plan well-formedness checks (verify/progress.py).

Uses simple toy tools — no tau2 or airline domain required.
Each check (structurally_reach, guard_feasible, precondition_feasible,
ensures_hold, sub_plans_verified) is tested with concrete pass/fail cases.
"""
from __future__ import annotations

import pytest

from soteria.plan.plan import Plan
from soteria.utils.compile import ToolRegistry, PlanRegistry, tool_def_from_callable
from soteria.verify.progress import (
    structurally_reach,
    guard_feasible,
    precondition_feasible,
    ensures_hold,
    sub_plans_verified,
)


# ---------------------------------------------------------------------------
# Fixtures — shared across all tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def no_tools():
    """ToolRegistry with no user-defined tools."""
    return ToolRegistry()


@pytest.fixture(scope="module")
def simple_tools():
    """ToolRegistry with two minimal tools and contracts."""
    tr = ToolRegistry()

    def fetch(id: str) -> int:
        """Fetch an integer by id."""
        return 0

    def store(id: str, value: int) -> bool:
        """Store a value; requires id non-empty and value positive."""
        return True

    tool_def_from_callable(fetch, tr, pre="id != ''", post="$__result__ >= 0")
    tool_def_from_callable(store, tr, pre="id != '' AND value > 0")
    return tr


@pytest.fixture(scope="module")
def pr():
    return PlanRegistry()


def compile_one(text: str, tr: ToolRegistry, plan_registry: PlanRegistry) -> Plan:
    # Legacy brace DSL — tests have not been migrated to Python syntax yet
    plans = Plan._parse_legacy_dsl_for_tests(text, tr, plan_registry)
    return list(plans.values())[0]


# ===========================================================================
# structurally_reach
# ===========================================================================

class TestStructurallyReach:

    def test_linear_chain_passes(self, no_tools, pr):
        plan = compile_one("""
        plan p {
            inputs { }
            start { { goto done } }
            accepting done
        }
        """, no_tools, pr)
        ok, dead = structurally_reach(plan)
        assert ok
        assert len(dead) == 0

    def test_two_paths_to_accepting_passes(self, no_tools, pr):
        plan = compile_one("""
        plan p {
            inputs { x: int = 0 }
            start {
                x > 5 => { goto hi }
                otherwise => { goto lo }
            }
            hi { { goto done } }
            lo { { goto done } }
            accepting done
        }
        """, no_tools, pr)
        ok, dead = structurally_reach(plan)
        assert ok

    def test_dead_end_state_detected(self, no_tools, pr):
        """'stuck' has no outgoing transitions and is not accepting."""
        plan = compile_one("""
        plan p {
            inputs { }
            start { { goto stuck } }
            stuck { }
            accepting done
        }
        """, no_tools, pr)
        ok, dead = structurally_reach(plan)
        assert not ok
        assert "stuck" in dead

    def test_halting_state_is_valid_terminal(self, no_tools, pr):
        plan = compile_one("""
        plan p {
            inputs { }
            start { { goto rejected } }
            halting rejected
        }
        """, no_tools, pr)
        ok, dead = structurally_reach(plan)
        assert ok

    def test_state_with_edge_to_dead_end_also_dead(self, no_tools, pr):
        """If A → B and B is a dead end, A is also a dead end."""
        plan = compile_one("""
        plan p {
            inputs { }
            start { { goto stuck } }
            stuck { { goto also_stuck } }
            also_stuck { }
            accepting done
        }
        """, no_tools, pr)
        ok, dead = structurally_reach(plan)
        assert not ok
        assert "stuck" in dead
        assert "also_stuck" in dead

    def test_mixed_accept_halt_all_reachable(self, no_tools, pr):
        plan = compile_one("""
        plan p {
            inputs { x: int = 0 }
            start {
                x > 0 => { goto success }
                otherwise => { goto failure }
            }
            accepting success
            halting failure
        }
        """, no_tools, pr)
        ok, dead = structurally_reach(plan)
        assert ok


# ===========================================================================
# guard_feasible
# ===========================================================================

class TestGuardFeasible:

    def test_unconditional_transition_passes(self, no_tools, pr):
        plan = compile_one("""
        plan p {
            inputs { }
            start { { goto done } }
            accepting done
        }
        """, no_tools, pr)
        ok, msg = guard_feasible(plan)
        assert ok

    def test_satisfiable_guard_passes(self, no_tools, pr):
        # Use symbolic input (no concrete value) so both guard branches are feasible
        plan = compile_one("""
        plan p {
            inputs { x: int }
            start {
                x > 0 => { goto yes }
                otherwise => { goto no }
            }
            accepting yes
            halting no
        }
        """, no_tools, pr)
        ok, msg = guard_feasible(plan)
        assert ok, msg

    def test_no_outgoing_from_non_accepting_fails(self, no_tools, pr):
        """guard_feasible catches a non-accepting state with no outgoing transitions."""
        plan = compile_one("""
        plan p {
            inputs { }
            start { { goto stuck } }
            stuck { }
            accepting done
        }
        """, no_tools, pr)
        ok, msg = guard_feasible(plan)
        assert not ok
        assert "stuck" in msg

    def test_otherwise_covers_all_cases_passes(self, no_tools, pr):
        # Symbolic input ensures both branches are feasible
        plan = compile_one("""
        plan p {
            inputs { x: int }
            start {
                x > 10 => { goto hi }
                otherwise => { goto lo }
            }
            accepting hi
            accepting lo
        }
        """, no_tools, pr)
        ok, msg = guard_feasible(plan)
        assert ok, msg

    def test_intermediate_state_with_outgoing_passes(self, no_tools, pr):
        plan = compile_one("""
        plan p {
            inputs { x: int }
            start { { goto check } }
            check {
                x > 0 => { goto done }
                otherwise => { goto fail }
            }
            accepting done
            halting fail
        }
        """, no_tools, pr)
        ok, msg = guard_feasible(plan)
        assert ok, msg

    def test_multi_state_all_feasible_passes(self, no_tools, pr):
        plan = compile_one("""
        plan p {
            inputs { x: int }
            start {
                x > 0 => { goto a }
                otherwise => { goto done }
            }
            a {
                x > 10 => { goto b }
                otherwise => { goto done }
            }
            b { { goto done } }
            accepting done
        }
        """, no_tools, pr)
        ok, msg = guard_feasible(plan)
        assert ok, msg


# ===========================================================================
# precondition_feasible
# ===========================================================================

class TestPreconditionFeasible:

    def test_no_tools_trivially_passes(self, no_tools, pr):
        plan = compile_one("""
        plan p {
            inputs { x: int = 0 }
            start {
                x >= 0 => { goto pos }
                otherwise => { goto neg }
            }
            accepting pos
            halting neg
        }
        """, no_tools, pr)
        ok, msg = precondition_feasible(plan)
        assert ok

    def test_satisfiable_precondition_passes(self, simple_tools, pr):
        """Guard implies tool precondition — verification should pass."""
        plan = compile_one("""
        plan p {
            inputs { id: string = 'abc' }
            vars { v: int }
            start {
                id != '' => {
                    call fetch(id)
                    v = $__result__
                    goto done
                }
                otherwise => { goto done }
            }
            accepting done
        }
        """, simple_tools, pr)
        ok, msg = precondition_feasible(plan)
        assert ok, msg

    def test_violated_precondition_fails(self, simple_tools, pr):
        """Unconditional call to fetch with id='' violates its precondition id!=''."""
        # No 'otherwise' branch — the only transition calls fetch, which requires id!=''.
        plan = compile_one("""
        plan p {
            inputs {
                id: string = ''
            }
            vars { v: int }
            start {
                {
                    call fetch(id)
                    v = $__result__
                    goto done
                }
            }
            accepting done
        }
        """, simple_tools, pr)
        ok, msg = precondition_feasible(plan)
        assert not ok

    def test_store_positive_value_passes(self, simple_tools, pr):
        """store requires value > 0; guarding on value > 0 makes it feasible."""
        plan = compile_one("""
        plan p {
            inputs {
                id: string = 'x'
                value: int = 5
            }
            vars { ok: bool }
            start {
                id != '' AND value > 0 => {
                    call store(id, value)
                    ok = $__result__
                    goto done
                }
                otherwise => { goto done }
            }
            accepting done
        }
        """, simple_tools, pr)
        ok, msg = precondition_feasible(plan)
        assert ok, msg

    def test_store_zero_value_fails(self, simple_tools, pr):
        """Unconditional call to store with value=0 violates store's precondition value>0."""
        # No 'otherwise' — the only transition calls store with value=0.
        plan = compile_one("""
        plan p {
            inputs {
                id: string = 'x'
                value: int = 0
            }
            vars { ok: bool }
            start {
                {
                    call store(id, value)
                    ok = $__result__
                    goto done
                }
            }
            accepting done
        }
        """, simple_tools, pr)
        ok, msg = precondition_feasible(plan)
        assert not ok


# ===========================================================================
# ensures_hold
# ===========================================================================

class TestEnsuresHold:

    def test_no_ensures_passes(self, no_tools, pr):
        plan = compile_one("""
        plan p {
            inputs { }
            start { { goto done } }
            accepting done
        }
        """, no_tools, pr)
        ok, msg = ensures_hold(plan)
        assert ok

    def test_satisfied_ensures_passes(self, no_tools, pr):
        """result = x where x=5 satisfies result >= 0."""
        plan = compile_one("""
        plan p_ens_sat {
            inputs {
                x: int = 5
            }
            outputs { result: int }
            ensures { result >= 0 }
            start {
                {
                    result = x
                    goto done
                }
            }
            accepting done
        }
        """, no_tools, pr)
        ok, msg = ensures_hold(plan)
        assert ok, msg

    def test_violated_ensures_fails(self, no_tools, pr):
        """result = x where x=5, but ensures requires result < 0."""
        plan = compile_one("""
        plan p_ens_viol {
            inputs {
                x: int = 5
            }
            outputs { result: int }
            ensures { result < 0 }
            start {
                {
                    result = x
                    goto done
                }
            }
            accepting done
        }
        """, no_tools, pr)
        ok, msg = ensures_hold(plan)
        assert not ok

    def test_ensures_with_two_accepting_states(self, no_tools, pr):
        """Ensures must hold at ALL accepting states."""
        plan = compile_one("""
        plan p_ens_two {
            inputs { x: int }
            outputs { result: int }
            ensures { result >= 0 }
            start {
                x > 0 => {
                    result = x
                    goto pos
                }
                otherwise => {
                    result = 0
                    goto zero
                }
            }
            accepting pos
            accepting zero
        }
        """, no_tools, pr)
        ok, msg = ensures_hold(plan)
        assert ok, msg

    def test_ensures_violated_on_one_path(self, no_tools, pr):
        """Ensures fails when result can be 0 (violates result > 0)."""
        plan = compile_one("""
        plan p_ens_path {
            inputs { x: int }
            outputs { result: int }
            ensures { result > 0 }
            start {
                x > 0 => {
                    result = x
                    goto done
                }
                otherwise => {
                    result = 0
                    goto done
                }
            }
            accepting done
        }
        """, no_tools, pr)
        # result = 0 when x <= 0, which violates result > 0
        ok, msg = ensures_hold(plan)
        assert not ok

    def test_constant_ensures(self, no_tools, pr):
        plan = compile_one("""
        plan p_ens_const {
            inputs { }
            outputs { result: int }
            ensures { result == 42 }
            start {
                {
                    result = 42
                    goto done
                }
            }
            accepting done
        }
        """, no_tools, pr)
        ok, msg = ensures_hold(plan)
        assert ok, msg


# ===========================================================================
# sub_plans_verified
# ===========================================================================

class TestSubPlansVerified:

    def test_no_subplans_no_registry_passes(self, no_tools, pr):
        plan = compile_one("""
        plan p {
            inputs { }
            start { { goto done } }
            accepting done
        }
        """, no_tools, pr)
        ok, msg = sub_plans_verified(plan, pr)
        assert ok

    def test_no_subplans_none_registry_passes(self, no_tools, pr):
        plan = compile_one("""
        plan p {
            inputs { }
            start { { goto done } }
            accepting done
        }
        """, no_tools, pr)
        ok, msg = sub_plans_verified(plan, None)
        assert ok


# ===========================================================================
# UnassignedOutput — output variable declared but never assigned
# ===========================================================================

class TestUnassignedOutput:

    def test_unassigned_output_raises(self, simple_tools, pr):
        """A plan with Outputs(result=int) where 'result' is never
        assigned should raise VerificationError at well-formedness time."""
        from soteria.utils.exceptions import VerificationError
        from soteria.verify.verifier import verify_plan

        plan_text = """
def main(id: str) -> Outputs(result=int):
    @state
    def start():
        x = call(fetch, id)
        goto(done)

    accepting(done)
"""
        plans = Plan.parse_from(plan_text, simple_tools, pr)
        plan = plans["main"]
        with pytest.raises(VerificationError, match="never assigned") as exc_info:
            verify_plan(plan, backend="z3", unrolling_bound=None)
        assert exc_info.value.spec == "UnassignedOutput"
        assert "result" in exc_info.value.message

    def test_assigned_output_passes(self, simple_tools):
        """A plan that correctly assigns its output variable should
        pass the well-formedness check."""
        from soteria.verify.verifier import verify_plan

        plan_text = """
def main(id: str) -> Outputs(result=int):
    requires(id != '')
    @state
    def start():
        result = call(fetch, id)
        goto(done)

    accepting(done)
"""
        plans = Plan.parse_from(plan_text, simple_tools, PlanRegistry())
        plan = plans["main"]
        verify_plan(plan, backend="z3", unrolling_bound=None)
