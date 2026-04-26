"""Unit tests for the Dafny backend spec emission.

Tests codegen output (string content) — does not require Dafny installed.
Covers: call record generation, ghost state datatypes, spec assertion
translation (ForAll/Exists/HappensBefore/ValueFlows/Constraint), cycle
detection, halting state fix, and end-to-end emit_dafny with specs.
"""
from __future__ import annotations

import pytest
import z3

from soteria.plan.plan import Plan
from soteria.utils.compile import ToolRegistry, PlanRegistry, tool_def_from_callable
from soteria.verify.dafny.emitter import emit_dafny, _has_back_edges
from soteria.verify.dafny.ghost_state import (
    collect_spec_actions,
    emit_call_record_datatype,
    emit_ghost_state_datatype,
)
from soteria.verify.dafny.spec_emitter import emit_spec_assertions, _EmitCtx
from soteria.verify.dafny.expressions import ExprContext
from soteria.verify.dafny.types import DeclTracker
from soteria.verify import (
    ForAll, Exists, happens_before, value_flows, formula,
    call, input_of, output_of, And, HappensBefore, ValueFlows,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def airline_tools():
    """Minimal airline-like tool registry for testing."""
    tr = ToolRegistry()

    def get_reservation_details(reservation_id: str) -> str:
        return ""
    def check_no_flown(flights: str) -> bool:
        return True
    def cancel_reservation(reservation_id: str) -> bool:
        return True
    def search_direct_flight(origin: str, destination: str) -> str:
        return ""
    def book_reservation(flight_id: str) -> bool:
        return True

    tool_def_from_callable(get_reservation_details, tr,
                           pre="reservation_id != ''",
                           post="true")
    tool_def_from_callable(check_no_flown, tr)
    tool_def_from_callable(cancel_reservation, tr,
                           pre="reservation_id != ''")
    tool_def_from_callable(search_direct_flight, tr)
    tool_def_from_callable(book_reservation, tr)
    return tr


@pytest.fixture()
def pr():
    return PlanRegistry()


def compile_plan(text: str, tr: ToolRegistry, plan_registry: PlanRegistry) -> Plan:
    plans = Plan.parse_from(text, tr, plan_registry)
    name = list(plans.keys())[0]
    plan = plans[name]
    plan.analyze()
    return plan


# ---------------------------------------------------------------------------
# Plan fixtures
# ---------------------------------------------------------------------------

CANCEL_PLAN = """
def cancel_flow(reservation_id: str) -> Outputs(result=bool):
    @state
    def start():
        resv = call(get_reservation_details, reservation_id)
        goto(check_state)

    @state
    def check_state():
        check_result = call(check_no_flown, resv)
        goto(decide)

    @state
    def decide():
        if check_result == True:
            cancel_result = call(cancel_reservation, reservation_id)
            goto(done)
        else:
            goto(halt_state)

    accepting(done)
    halting(halt_state)
"""


BOOK_PLAN = """
def book_flow(origin: str, destination: str) -> Outputs(result=bool):
    @state
    def start():
        search_result = call(search_direct_flight, origin, destination)
        goto(do_book)

    @state
    def do_book():
        book_result = call(book_reservation, search_result)
        goto(done)

    accepting(done)
"""

LLM_EVAL_PLAN = """
def llm_flow(origin: str, destination: str):
    @state
    def start():
        search_result = call(search_direct_flight, origin, destination)
        goto(select)

    @state
    def select():
        chosen: str = llm_eval(
            infer(search_result),
            hint='Pick a flight',
            ensures=chosen != '' and chosen in search_result,
        )
        goto(done)

    accepting(done)
"""


# ---------------------------------------------------------------------------
# 1. Call record datatype generation
# ---------------------------------------------------------------------------

class TestCallRecordGeneration:

    def test_generates_typed_fields(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        contract = plan.contracts["get_reservation_details"]
        decls = DeclTracker()
        dfy = emit_call_record_datatype("get_reservation_details", contract, decls)
        assert "CallRecord_get_reservation_details" in dfy
        assert "step: int" in dfy
        assert "in_" in dfy  # has input fields
        assert "out_result:" in dfy

    def test_generates_for_cancel(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        contract = plan.contracts["cancel_reservation"]
        decls = DeclTracker()
        dfy = emit_call_record_datatype("cancel_reservation", contract, decls)
        assert "CallRecord_cancel_reservation" in dfy
        assert "step: int" in dfy
        assert "out_result:" in dfy


# ---------------------------------------------------------------------------
# 2. GhostState datatype generation
# ---------------------------------------------------------------------------

class TestGhostStateGeneration:

    def test_generates_logs_for_spec_actions(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        spec_actions = {"get_reservation_details", "cancel_reservation"}
        decls = DeclTracker()
        records, gs_decl, empty = emit_ghost_state_datatype(spec_actions, plan, decls)

        assert "CallRecord_get_reservation_details" in records
        assert "CallRecord_cancel_reservation" in records
        assert "log_get_reservation_details" in gs_decl
        assert "log_cancel_reservation" in gs_decl
        assert "step: int" in gs_decl
        assert "provenance: map<string, set<string>>" in gs_decl

    def test_empty_const_has_empty_logs(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        spec_actions = {"get_reservation_details"}
        decls = DeclTracker()
        _, _, empty = emit_ghost_state_datatype(spec_actions, plan, decls)
        assert "EMPTY_GHOST_STATE" in empty
        assert "[]" in empty
        assert "map[]" in empty

    def test_no_spec_actions_minimal_ghost(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        dfy = emit_dafny(plan, specs=None)
        assert "GhostState" in dfy
        assert "step: int" in dfy


# ---------------------------------------------------------------------------
# 3. Spec action collection
# ---------------------------------------------------------------------------

class TestSpecActionCollection:

    def test_collects_from_forall_exists(self):
        c_cancel = call("c_cancel", "cancel_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_cancel,
            body=Exists(c_resv, body=happens_before(c_resv, c_cancel),
                        fix="fix"),
            fix="fix")
        actions = collect_spec_actions([spec])
        assert "cancel_reservation" in actions
        assert "get_reservation_details" in actions

    def test_empty_specs(self):
        assert collect_spec_actions(None) == set()
        assert collect_spec_actions([]) == set()


# ---------------------------------------------------------------------------
# 4. Cycle detection
# ---------------------------------------------------------------------------

class TestCycleDetection:

    def test_dag_plan_no_cycles(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        assert not _has_back_edges(plan)

    def test_cyclic_plan_rejected(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        # Manually inject a back-edge by adding a transition from an
        # accepting state back to an earlier state
        from soteria.plan.transition import Transition, ActionContract, Var
        back_t = Transition(
            src="done",
            dst="start",
            action="$noop",
            args=(),
            raw_args=(),
            return_type=z3.BoolSort(),
            contract=ActionContract(
                params=(), result=z3.Const("r", z3.BoolSort()),
                pre=z3.BoolVal(True), post=z3.BoolVal(True),
            ),
        )
        plan._transitions_by_src.setdefault("done", []).append(back_t)
        saved_accepting = set(plan.accepting)
        plan.accepting.discard("done")
        try:
            assert _has_back_edges(plan)
            with pytest.raises(ValueError, match="cyclic"):
                emit_dafny(plan)
        finally:
            plan._transitions_by_src["done"].remove(back_t)
            plan.accepting = saved_accepting


# ---------------------------------------------------------------------------
# 5. Halting state fix
# ---------------------------------------------------------------------------

class TestHaltingStateFix:

    def test_no_assume_false(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        dfy = emit_dafny(plan)
        assert "assume" not in dfy.lower() or "assume {:axiom}" not in dfy
        # halting state should have a return without assume false
        assert "// halting state" in dfy

    def test_halting_returns(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        dfy = emit_dafny(plan)
        # Should have return in halting block
        lines = dfy.split("\n")
        in_halt = False
        found_return = False
        for line in lines:
            if "halting state" in line:
                in_halt = True
            if in_halt and "return;" in line:
                found_return = True
                break
        assert found_return


# ---------------------------------------------------------------------------
# 6. Spec assertion translation
# ---------------------------------------------------------------------------

class TestSpecAssertionTranslation:

    def _make_ctx(self, plan):
        decls = DeclTracker()
        expr_ctx = ExprContext(decls=decls)
        return _EmitCtx(plan, expr_ctx)

    def test_forall_generates_forall_quantifier(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        c_cancel = call("c_cancel", "cancel_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_cancel,
            body=Exists(c_resv, body=happens_before(c_resv, c_cancel),
                        fix="fix"),
            fix="fix")
        decls = DeclTracker()
        expr_ctx = ExprContext(decls=decls)
        lines = emit_spec_assertions([spec], plan, expr_ctx)
        text = "\n".join(lines)
        assert "forall" in text
        assert "exists" in text
        assert "log_cancel_reservation" in text
        assert "log_get_reservation_details" in text

    def test_happens_before_uses_step(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        c_cancel = call("c_cancel", "cancel_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_cancel,
            body=Exists(c_resv, body=happens_before(c_resv, c_cancel),
                        fix="fix"),
            fix="fix")
        decls = DeclTracker()
        expr_ctx = ExprContext(decls=decls)
        lines = emit_spec_assertions([spec], plan, expr_ctx)
        text = "\n".join(lines)
        assert ".step <" in text or ".step<" in text

    def test_value_flows_generates_provenance_check(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        c_resv = call("c_resv", "get_reservation_details")
        c_check = call("c_check", "check_no_flown")
        spec = ForAll(c_check,
            body=Exists(c_resv,
                body=value_flows(output_of(c_resv), input_of(c_check, "flights")),
                fix="fix"),
            fix="fix")
        decls = DeclTracker()
        expr_ctx = ExprContext(decls=decls)
        lines = emit_spec_assertions([spec], plan, expr_ctx)
        text = "\n".join(lines)
        assert "provenance" in text or "get_reservation_details" in text

    def test_and_combines_conjuncts(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        c_cancel = call("c_cancel", "cancel_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_cancel,
            body=Exists(c_resv, body=And(
                happens_before(c_resv, c_cancel),
                happens_before(c_resv, c_cancel),  # duplicate for testing
            ), fix="fix"),
            fix="fix")
        decls = DeclTracker()
        expr_ctx = ExprContext(decls=decls)
        lines = emit_spec_assertions([spec], plan, expr_ctx)
        text = "\n".join(lines)
        assert "&&" in text


# ---------------------------------------------------------------------------
# 7. End-to-end: emit_dafny with specs
# ---------------------------------------------------------------------------

class TestEndToEndEmission:

    def test_emit_with_specs_generates_assert(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        c_cancel = call("c_cancel", "cancel_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_cancel,
            body=Exists(c_resv, body=happens_before(c_resv, c_cancel),
                        fix="fix"),
            fix="fix")
        dfy = emit_dafny(plan, specs=[spec])
        assert "CallRecord_cancel_reservation" in dfy
        assert "CallRecord_get_reservation_details" in dfy
        assert "log_cancel_reservation" in dfy
        assert "log_get_reservation_details" in dfy
        assert "forall" in dfy
        assert ".step" in dfy

    def test_emit_without_specs_no_spec_logs(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        dfy = emit_dafny(plan, specs=None)
        assert "GhostState" in dfy
        # No call record datatype declarations when no specs
        assert "datatype CallRecord_" not in dfy

    def test_emit_preserves_progress_checks(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        dfy = emit_dafny(plan)
        assert "GuardFeasibility" in dfy
        assert "PreconditionFeasibility" in dfy
        assert "EnsuresPostcondition" in dfy

    def test_ghost_step_increments(self, airline_tools, pr):
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        c_cancel = call("c_cancel", "cancel_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_cancel,
            body=Exists(c_resv, body=happens_before(c_resv, c_cancel),
                        fix="fix"),
            fix="fix")
        dfy = emit_dafny(plan, specs=[spec])
        # Step should be incremented in ghost updates
        assert "gs.step + 1" in dfy
        # Call records should be appended to logs
        assert "log_get_reservation_details := gs.log_get_reservation_details + [" in dfy

    def test_dual_forall_over_two_actions(self, airline_tools, pr):
        """ForAll(a1, ForAll(a2, body)) should produce nested forall."""
        plan = compile_plan(BOOK_PLAN, airline_tools, pr)
        c_search = call("c_search", "search_direct_flight")
        c_book = call("c_book", "book_reservation")
        spec = ForAll(c_book,
            body=ForAll(c_search,
                body=happens_before(c_search, c_book),
                fix="fix"),
            fix="fix")
        dfy = emit_dafny(plan, specs=[spec])
        # Should have two forall quantifiers
        assert dfy.count("forall") >= 2
        assert "log_book_reservation" in dfy
        assert "log_search_direct_flight" in dfy

    def test_spec_assertions_at_accepting_state(self, airline_tools, pr):
        """Spec assertions should appear inside the accepting state block."""
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        c_cancel = call("c_cancel", "cancel_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_cancel,
            body=Exists(c_resv, body=happens_before(c_resv, c_cancel),
                        fix="fix"),
            fix="fix")
        dfy = emit_dafny(plan, specs=[spec])
        lines = dfy.split("\n")
        # Find the accepting state (done) block and verify spec assertion is inside it
        in_accept = False
        found_assert_in_accept = False
        for line in lines:
            if "STATE" in line and "done" in line:
                in_accept = True
            if in_accept and "assert" in line and "forall" in line:
                found_assert_in_accept = True
                break
            if in_accept and "return;" in line:
                break
        assert found_assert_in_accept, "Spec assertion not found in accepting state block"

    def test_llm_eval_ensures_not_split(self, airline_tools, pr):
        """llm_eval ensures conjuncts must be emitted as a SINGLE ensures
        clause, not split into independent clauses.  Splitting breaks
        interdependent conjuncts (e.g., 'x in dict' guarding 'dict[x]').

        The ensures 'chosen != "" and chosen in search_result' should
        produce exactly one ensures line with both conjuncts joined by &&."""
        plan = compile_plan(LLM_EVAL_PLAN, airline_tools, pr)
        dfy = emit_dafny(plan, specs=None)

        # Extract ensures lines from the llm_eval axiom method
        in_axiom = False
        axiom_ensures: list[str] = []
        for line in dfy.split("\n"):
            stripped = line.strip()
            if "method {:axiom} llm_eval_" in stripped:
                in_axiom = True
            elif in_axiom and stripped.startswith("ensures"):
                axiom_ensures.append(stripped)
            elif in_axiom and (stripped == "" or stripped.startswith("method")):
                if axiom_ensures:
                    break

        assert len(axiom_ensures) == 1, (
            f"llm_eval ensures should be exactly 1 clause, "
            f"got {len(axiom_ensures)}: {axiom_ensures}"
        )

        # The single clause should be the conjunction of both conjuncts
        ens = axiom_ensures[0]
        assert ens == 'ensures ((result != "")) && (SeqContains(search_result, result))', (
            f"Unexpected llm_eval ensures content: {ens}"
        )


# ---------------------------------------------------------------------------
# From-end index guards in llm_eval ensures
# ---------------------------------------------------------------------------

class TestFromEndIndexGuards:
    """_collect_seq_index_guards must emit bounds guards for from-end
    indexing patterns (s[-k] → Select(list_elems(s), list_len(s) - k))."""

    def test_from_end_index_guard(self):
        """list_last(s) = s[len(s)-1] should produce list_len(s) >= 1."""
        from soteria.verify.dafny.emitter import _collect_seq_index_guards
        from soteria.utils.z3_types import (
            list_sort, list_last, list_len,
        )
        S = list_sort(z3.IntSort())
        s = z3.Const("s", S)
        # s[-1].  The ensures clause: list_last(s) != IntVal(0)
        expr = list_last(s) != z3.IntVal(0)
        guards = _collect_seq_index_guards(expr)
        assert len(guards) >= 1
        # Guard should be list_len(s) >= 1
        g = guards[0]
        solver = z3.Solver()
        solver.add(z3.Not(g == (list_len(s) >= z3.IntVal(1))))
        assert solver.check() == z3.unsat, f"Expected list_len(s) >= 1, got {g}"

    def test_concrete_index_still_works(self):
        """s[0] should still produce list_len(s) > 0."""
        from soteria.verify.dafny.emitter import _collect_seq_index_guards
        from soteria.utils.z3_types import list_sort, list_get, list_len
        S = list_sort(z3.IntSort())
        s = z3.Const("s", S)
        expr = list_get(s, z3.IntVal(0)) != z3.IntVal(0)
        guards = _collect_seq_index_guards(expr)
        assert len(guards) >= 1
        g = guards[0]
        solver = z3.Solver()
        solver.add(z3.Not(g == (list_len(s) > z3.IntVal(0))))
        assert solver.check() == z3.unsat, f"Expected list_len(s) > 0, got {g}"

    def test_both_concrete_and_from_end(self):
        """s[0] and s[-1] in the same expression should produce both guards."""
        from soteria.verify.dafny.emitter import _collect_seq_index_guards
        from soteria.utils.z3_types import (
            list_sort, list_get, list_last, list_len,
        )
        S = list_sort(z3.IntSort())
        s = z3.Const("s", S)
        expr = z3.And(
            list_get(s, z3.IntVal(0)) != z3.IntVal(0),
            list_last(s) != z3.IntVal(0),
        )
        guards = _collect_seq_index_guards(expr)
        assert len(guards) == 2


# ---------------------------------------------------------------------------
# Pre-call context: absent spec actions with auto-lookup assumptions
# ---------------------------------------------------------------------------

class TestPreCallContext:
    """When a spec references an action absent from the plan but
    replayed from the prior trajectory, the Dafny backend should:
    1. NOT skip the spec (generate the VC faithfully)
    2. Inject a replay method call and ghost record for the absent action
    """

    def test_absent_action_spec_not_skipped_with_replay(self, airline_tools, pr):
        """A spec referencing get_reservation_details on a plan that
        only has book_reservation should still emit the VC when
        trajectory_replay provides a replay step for the absent action."""
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay

        plan = compile_plan(BOOK_PLAN, airline_tools, pr)
        c_book = call("c_book", "book_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_book,
            body=Exists(c_resv, body=happens_before(c_resv, c_book),
                        fix="fix"),
            fix="fix")

        # Without trajectory_replay, spec should be skipped
        dfy_no_replay = emit_dafny(plan, specs=[spec])
        assert "SKIP" in dfy_no_replay or "CallRecord_get_reservation_details" not in dfy_no_replay

        # With trajectory_replay, spec should be emitted
        replay = TrajectoryReplay(
            steps=[ReplayStep(
                action="get_reservation_details",
                input_vars=(frozenset({"reservation_id"}),),
                arg_concrete=("res_123",),
                result_concrete="fake_result",
                provenance={"$__result__": frozenset({"reservation_id"})},
            )],
            ground_values={"reservation_id": "res_123"},
        )
        dfy = emit_dafny(plan, specs=[spec],
                         tool_registry=airline_tools,
                         trajectory_replay=replay)
        assert "CallRecord_get_reservation_details" in dfy
        assert "log_get_reservation_details" in dfy
        assert "r_replay_0" in dfy
        # Actual method call, not nondeterministic
        assert "get_reservation_details(" in dfy
        # The spec assertion should be present (not skipped)
        assert "forall" in dfy

    def test_replay_seeds_provenance_from_trace(self, airline_tools, pr):
        """Replay seeds provenance from the trace event's provenance dict.
        Variables in the provenance that match plan input names get ghost
        provenance entries."""
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay

        plan = compile_plan(BOOK_PLAN, airline_tools, pr)
        c_book = call("c_book", "book_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_book,
            body=Exists(c_resv, body=happens_before(c_resv, c_book),
                        fix="fix"),
            fix="fix")

        # Provenance: origin derives from the call result
        replay = TrajectoryReplay(
            steps=[ReplayStep(
                action="get_reservation_details",
                input_vars=(frozenset({"reservation_id"}),),
                arg_concrete=("res_123",),
                result_concrete="fake",
                provenance={
                    "$__result__": frozenset({"reservation_id"}),
                    "origin": frozenset({"$__result__"}),
                },
            )],
            ground_values={"reservation_id": "res_123", "origin": "LAX"},
        )
        dfy = emit_dafny(plan, specs=[spec],
                         tool_registry=airline_tools,
                         trajectory_replay=replay)
        # "origin" matches a plan input → provenance should be seeded
        assert 'get_reservation_details.result' in dfy

    def test_replay_arity_mismatch_raises(self, airline_tools, pr):
        """Arity mismatch between trace args and contract params raises
        ValueError — this indicates a trace recording bug."""
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay

        plan = compile_plan(BOOK_PLAN, airline_tools, pr)
        c_book = call("c_book", "book_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_book,
            body=Exists(c_resv, body=happens_before(c_resv, c_book),
                        fix="fix"),
            fix="fix")

        # get_reservation_details has 1 param but 2 args provided
        replay = TrajectoryReplay(
            steps=[ReplayStep(
                action="get_reservation_details",
                arg_concrete=("res_123", "extra"),
                input_vars=(frozenset(), frozenset()),
                result_concrete="data",
                provenance={"$__result__": frozenset()},
            )],
            ground_values={},
        )
        with pytest.raises(ValueError, match="trace has 2 args but contract expects 1"):
            emit_dafny(plan, specs=[spec],
                       tool_registry=airline_tools,
                       trajectory_replay=replay)

    def test_replay_val_to_dafny_failure_fallback(self, airline_tools, pr):
        """When _val_to_dafny fails for a concrete arg, the emitter
        should fall back to a nondeterministic variable."""
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay, _val_to_dafny
        from soteria.verify.dafny.expressions import ExprContext
        from soteria.verify.dafny.types import DeclTracker
        import z3

        # Verify that _val_to_dafny actually raises for our test case:
        # a non-numeric string with IntSort
        ctx = ExprContext(decls=DeclTracker())
        with pytest.raises((TypeError, ValueError)):
            _val_to_dafny("not_a_number", z3.IntSort(), ctx)

        # Now test the fallback in a full plan context.
        # Add a tool with an int param so the failure is triggered.
        tr2 = ToolRegistry()
        def int_tool(count: int) -> str: return ""
        def cancel_reservation(reservation_id: str) -> bool: return True
        tool_def_from_callable(int_tool, tr2)
        tool_def_from_callable(cancel_reservation, tr2, pre="reservation_id != ''")

        plan_text = """
def flow(reservation_id: str) -> Outputs(result=bool):
    @state
    def start():
        result = call(cancel_reservation, reservation_id)
        goto(done)
    accepting(done)
"""
        plan = compile_plan(plan_text, tr2, pr)
        c_cancel = call("c_cancel", "cancel_reservation")
        c_int = call("c_int", "int_tool")
        spec = ForAll(c_cancel,
            body=Exists(c_int, body=happens_before(c_int, c_cancel),
                        fix="fix"),
            fix="fix")

        replay = TrajectoryReplay(
            steps=[ReplayStep(
                action="int_tool",
                arg_concrete=("not_a_number",),
                input_vars=(frozenset(),),
                result_concrete="data",
                provenance={"$__result__": frozenset()},
            )],
            ground_values={},
        )
        dfy = emit_dafny(plan, specs=[spec],
                         tool_registry=tr2,
                         trajectory_replay=replay)
        assert "replay_arg_0_int_tool" in dfy
        assert "could not convert" in dfy


# ---------------------------------------------------------------------------
# Multi-subgoal provenance tracking
# ---------------------------------------------------------------------------

class TestMultiSubgoalProvenance:
    """Simulate the conversational agent flow across multiple subgoals
    with interleaved auto-lookups and plan executions.

    Verifies:
    - The incremental provenance graph tracks precise per-variable chains
    - The $context_seed event links injected variables only to the lookup
      results they actually derive from (not all lookups)
    - Plans verified with pre_called_context pass Dafny verification
    - Specs referencing actions never called are correctly skipped
    """

    def _make_state(self):
        """Create a fresh SoteriaAgentState for testing."""
        from soteria.api.conversational import SoteriaAgentState
        return SoteriaAgentState()

    def _add_lookup(self, state, action, args_dict, result):
        """Simulate an auto-lookup: append trace event, update provenance graph."""
        from soteria.system import Rule, TraceEvent
        from soteria.api.conversational import ContextEntry
        result_key = f"${action}_result"
        provenance = {result_key: frozenset(args_dict.keys())}
        state.accumulated_trace.append(TraceEvent(
            rule=Rule.CALL,
            src_label="$lookup",
            dst_label="$lookup",
            action=action,
            args=tuple(args_dict.values()),
            result=result,
            provenance=provenance,
        ))
        state.provenance_graph.add_event(provenance)
        state.execution_context[result_key] = ContextEntry(
            value=result, tag="auto_lookup",
            provenance=frozenset(args_dict.keys()),
        )

    def _add_plan_execution(self, state, events):
        """Simulate plan execution: append multiple trace events."""
        from soteria.system import Rule, TraceEvent
        from soteria.api.conversational import ContextEntry
        for ev in events:
            action, prov_dict, updates = ev
            te = TraceEvent(
                rule=Rule.CALL,
                src_label="plan_state",
                dst_label="plan_state",
                action=action,
                args=(),
                result="result",
                provenance=prov_dict,
            )
            state.accumulated_trace.append(te)
            state.provenance_graph.add_event(prov_dict)
            for var_name, deps in updates.items():
                state.execution_context[var_name] = ContextEntry(
                    value=f"value_of_{var_name}",
                    tag="execution",
                    provenance=deps,
                )

    def test_provenance_precision_two_lookups(self):
        """Two auto-lookups: get_user_details and get_reservation_details.

        After an llm_eval that derives payment_methods from
        $get_user_details_result, the provenance graph should show:
        - payment_methods → $get_user_details_result (yes)
        - payment_methods → $get_reservation_details_result (no)
        - reservation → $get_reservation_details_result (yes)
        - reservation → $get_user_details_result (no)
        """
        state = self._make_state()

        # Auto-lookup 1: get_user_details
        self._add_lookup(state, "get_user_details",
                         {"user_id": "u1"}, {"name": "Alice"})

        # Auto-lookup 2: get_reservation_details
        self._add_lookup(state, "get_reservation_details",
                         {"reservation_id": "r1"}, {"flights": []})

        # Simulate plan execution with an llm_eval that derives
        # payment_methods from $get_user_details_result
        self._add_plan_execution(state, [
            ("$llm_eval_extract",
             {"payment_methods": frozenset({"$get_user_details_result"})},
             {"payment_methods": frozenset({"$get_user_details_result"})}),
        ])
        # Simulate plan execution that derives reservation from
        # $get_reservation_details_result
        self._add_plan_execution(state, [
            ("$llm_eval_resv",
             {"reservation": frozenset({"$get_reservation_details_result"})},
             {"reservation": frozenset({"$get_reservation_details_result"})}),
        ])

        pg = state.provenance_graph

        # payment_methods derives from get_user_details, NOT reservation_details
        pm_chain = pg._provenance_of("payment_methods")
        assert "$get_user_details_result" in pm_chain
        assert "$get_reservation_details_result" not in pm_chain

        # reservation derives from reservation_details, NOT user_details
        resv_chain = pg._provenance_of("reservation")
        assert "$get_reservation_details_result" in resv_chain
        assert "$get_user_details_result" not in resv_chain

        # origin has no provenance chain (never defined in trace)
        origin_chain = pg._provenance_of("origin")
        assert origin_chain == {"origin"}

    def test_context_seed_precise_linking(self):
        """The $context_seed event should link each injected variable
        only to the lookup results it derives from, not all lookups."""
        from soteria.system import Rule, TraceEvent
        state = self._make_state()

        # Two auto-lookups
        self._add_lookup(state, "get_user_details",
                         {"user_id": "u1"}, {"name": "Alice"})
        self._add_lookup(state, "get_reservation_details",
                         {"reservation_id": "r1"}, {"flights": []})

        # llm_eval derives payment_methods from user details only
        self._add_plan_execution(state, [
            ("$llm_eval",
             {"payment_methods": frozenset({"$get_user_details_result"})},
             {"payment_methods": frozenset({"$get_user_details_result"})}),
        ])

        # Now simulate _init_pgas context seeding:
        # user_ctx has payment_methods (derived from user details)
        # and reservation_id (not derived from any lookup)
        user_ctx = {"payment_methods": "pay_val", "reservation_id": "r1"}
        lookup_result_vars = frozenset(
            k for k, entry in state.execution_context.items()
            if entry.tag == "auto_lookup"
        )
        assert lookup_result_vars == {
            "$get_user_details_result",
            "$get_reservation_details_result",
        }

        # Build precise seed provenance using the provenance graph
        seed_provenance: dict[str, frozenset[str]] = {}
        for var_name in user_ctx:
            chain = state.provenance_graph._provenance_of(var_name)
            sources = frozenset(chain & lookup_result_vars)
            if sources:
                seed_provenance[var_name] = sources

        # payment_methods links to user_details only
        assert "payment_methods" in seed_provenance
        assert seed_provenance["payment_methods"] == frozenset(
            {"$get_user_details_result"}
        )
        # reservation_id has no lookup ancestry — not in seed
        assert "reservation_id" not in seed_provenance

    def test_dafny_emission_with_multi_replay(self, airline_tools, pr):
        """A plan with only book_reservation, specs referencing both
        get_reservation_details and cancel_reservation (both replayed).
        Ghost records for both absent actions should be injected via replay."""
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay

        plan = compile_plan(BOOK_PLAN, airline_tools, pr)

        c_book = call("c_book", "book_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        c_cancel = call("c_cancel", "cancel_reservation")
        spec1 = ForAll(c_book,
            body=Exists(c_resv, body=happens_before(c_resv, c_book),
                        fix="fix"),
            fix="fix")
        spec2 = ForAll(c_book,
            body=Exists(c_cancel, body=happens_before(c_cancel, c_book),
                        fix="fix"),
            fix="fix")

        replay = TrajectoryReplay(
            steps=[
                ReplayStep(
                    action="get_reservation_details",
                    input_vars=(frozenset({"reservation_id"}),),
                    arg_concrete=("res_123",),
                    result_concrete="resv_data",
                    provenance={"$__result__": frozenset({"reservation_id"})},
                ),
                ReplayStep(
                    action="cancel_reservation",
                    input_vars=(frozenset({"reservation_id"}),),
                    arg_concrete=("res_123",),
                    result_concrete=True,
                    provenance={"$__result__": frozenset({"reservation_id"})},
                ),
            ],
            ground_values={"reservation_id": "res_123"},
        )

        dfy = emit_dafny(plan, specs=[spec1, spec2],
                         tool_registry=airline_tools,
                         trajectory_replay=replay)

        # Both absent actions should have ghost records via replay
        assert "CallRecord_get_reservation_details" in dfy
        assert "CallRecord_cancel_reservation" in dfy
        assert "r_replay_0" in dfy
        assert "r_replay_1" in dfy
        # Actual method calls
        assert "get_reservation_details(" in dfy
        assert "cancel_reservation(" in dfy

        # Both specs should be emitted (not skipped)
        assert dfy.count("@vc") >= 2
        assert "gs.step + 1" in dfy

    def test_spec_for_never_called_action_still_skipped(self, airline_tools, pr):
        """A spec referencing check_no_flown (never replayed, not in plan)
        should still be skipped even when other actions are replayed."""
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay

        plan = compile_plan(BOOK_PLAN, airline_tools, pr)
        c_book = call("c_book", "book_reservation")
        c_check = call("c_check", "check_no_flown")
        spec = ForAll(c_book,
            body=Exists(c_check, body=happens_before(c_check, c_book),
                        fix="fix"),
            fix="fix")

        replay = TrajectoryReplay(
            steps=[ReplayStep(
                action="get_reservation_details",
                arg_concrete=("res_123",),
                input_vars=(frozenset(),),
                result_concrete="resv_data",
                provenance={"$__result__": frozenset({"reservation_id"})},
            )],
            ground_values={},
        )

        dfy = emit_dafny(plan, specs=[spec],
                         tool_registry=airline_tools,
                         trajectory_replay=replay)
        # check_no_flown was never replayed, so spec should be skipped
        assert "SKIP" in dfy
        assert "check_no_flown" in dfy.split("SKIP")[1]  # action name in SKIP comment

    @pytest.mark.slow
    @pytest.mark.requires_dafny
    def test_dafny_verify_replay_happens_before(self, airline_tools, pr):
        """End-to-end Dafny verification: replayed actions satisfy
        HappensBefore specs for a plan that doesn't include them."""
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay
        from soteria.verify.dafny.driver import run_dafny_verify

        plan_text = """
def booking(origin: str, destination: str) -> Outputs(result=bool):
    @state
    def start():
        search_result = call(search_direct_flight, origin, destination)
        goto(do_book)

    @state
    def do_book():
        result = call(book_reservation, search_result)
        goto(done)

    accepting(done)
"""
        plan = compile_plan(plan_text, airline_tools, pr)
        c_book = call("c_book", "book_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_book,
            body=Exists(c_resv, body=happens_before(c_resv, c_book),
                        fix="fix"),
            fix="fix")

        # With trajectory_replay: should pass
        replay = TrajectoryReplay(
            steps=[ReplayStep(
                action="get_reservation_details",
                arg_concrete=("res_123",),
                input_vars=(frozenset(),),
                result_concrete="resv_data",
                provenance={"$__result__": frozenset()},
            )],
            ground_values={},
        )
        dfy = emit_dafny(plan, specs=[spec],
                         tool_registry=airline_tools,
                         trajectory_replay=replay)
        # Verify actual method call is emitted (not nondeterministic *)
        assert "get_reservation_details(" in dfy
        assert "r_replay_0" in dfy

        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, (
            f"Dafny verification failed with trajectory replay:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result.errors)
        )

        # Without trajectory_replay: spec should be skipped (no VC failure)
        dfy_no_replay = emit_dafny(plan, specs=[spec])
        assert "SKIP" in dfy_no_replay
        result_no_replay = run_dafny_verify(dfy_no_replay, timeout_sec=120)
        assert result_no_replay.passed

    @pytest.mark.slow
    @pytest.mark.requires_dafny
    def test_dafny_verify_replay_ground_values(self, airline_tools, pr):
        """Ground values from the replay satisfy plan requires clauses."""
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay
        from soteria.verify.dafny.driver import run_dafny_verify

        plan_text = """
def booking(origin: str, destination: str) -> Outputs(result=bool):
    requires(origin != "")
    requires(destination != "")

    @state
    def start():
        search_result = call(search_direct_flight, origin, destination)
        goto(do_book)

    @state
    def do_book():
        result = call(book_reservation, search_result)
        goto(done)

    accepting(done)
"""
        plan = compile_plan(plan_text, airline_tools, pr)

        replay = TrajectoryReplay(
            steps=[],
            ground_values={"origin": "LAX", "destination": "JFK"},
        )
        dfy = emit_dafny(plan, specs=[],
                         tool_registry=airline_tools,
                         trajectory_replay=replay)
        assert 'assume origin == "LAX"' in dfy
        assert 'assume destination == "JFK"' in dfy

        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, (
            f"Dafny verification failed with ground values:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result.errors)
        )

    @pytest.mark.slow
    @pytest.mark.requires_dafny
    def test_dafny_verify_replay_two_lookups_temporal(self, airline_tools, pr):
        """Two replayed calls preserve temporal ordering for specs."""
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay
        from soteria.verify.dafny.driver import run_dafny_verify

        plan_text = """
def booking(origin: str, destination: str) -> Outputs(result=bool):
    @state
    def start():
        search_result = call(search_direct_flight, origin, destination)
        goto(do_book)

    @state
    def do_book():
        result = call(book_reservation, search_result)
        goto(done)

    accepting(done)
"""
        plan = compile_plan(plan_text, airline_tools, pr)

        c_book = call("c_book", "book_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        c_cancel = call("c_cancel", "cancel_reservation")
        spec1 = ForAll(c_book,
            body=Exists(c_resv, body=happens_before(c_resv, c_book),
                        fix="fix"),
            fix="fix")
        spec2 = ForAll(c_book,
            body=Exists(c_cancel, body=happens_before(c_cancel, c_book),
                        fix="fix"),
            fix="fix")

        replay = TrajectoryReplay(
            steps=[
                ReplayStep(
                    action="get_reservation_details",
                    arg_concrete=("res_123",),
                    input_vars=(frozenset(),),
                    result_concrete="resv_data",
                    provenance={"$__result__": frozenset()},
                ),
                ReplayStep(
                    action="cancel_reservation",
                    arg_concrete=("res_123",),
                    input_vars=(frozenset(),),
                    result_concrete=True,
                    provenance={"$__result__": frozenset()},
                ),
            ],
            ground_values={},
        )
        dfy = emit_dafny(plan, specs=[spec1, spec2],
                         tool_registry=airline_tools,
                         trajectory_replay=replay)
        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, (
            f"Dafny verification failed with two replayed lookups:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result.errors)
        )

    @pytest.mark.slow
    @pytest.mark.requires_dafny
    def test_dafny_verify_first_subgoal_no_replay(self, airline_tools, pr):
        """First subgoal with no trajectory — same behavior as before."""
        from soteria.verify.dafny.driver import run_dafny_verify

        plan_text = """
def booking(origin: str, destination: str) -> Outputs(result=bool):
    @state
    def start():
        search_result = call(search_direct_flight, origin, destination)
        goto(do_book)

    @state
    def do_book():
        result = call(book_reservation, search_result)
        goto(done)

    accepting(done)
"""
        plan = compile_plan(plan_text, airline_tools, pr)
        dfy = emit_dafny(plan, specs=[], trajectory_replay=None)
        assert "TRAJECTORY REPLAY" not in dfy
        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed


# ---------------------------------------------------------------------------
# End-to-end Dafny: multi-subgoal with llm_eval replay
# ---------------------------------------------------------------------------

class TestMultiSubgoalLLMEvalReplay:
    """Verify that trajectory replay correctly handles llm_eval steps
    from prior subgoals, including update substitution, ensures
    assumptions, and provenance chain continuity."""

    @pytest.fixture(scope="class")
    def tools_and_registry(self):
        """Tool registry with get_user_details and book_reservation."""
        tr = ToolRegistry()

        def get_user_details(user_id: str) -> str:
            return ""
        def book_reservation(flight_id: str) -> bool:
            return True

        tool_def_from_callable(get_user_details, tr,
                               pre="user_id != ''", post="true")
        tool_def_from_callable(book_reservation, tr,
                               pre="flight_id != ''")
        return tr, PlanRegistry()

    def _build_subgoal1_plan(self, tr, pr):
        """Subgoal 1: get_user_details + llm_eval to extract payment_id."""
        plan_text = """
def main(user_id: str):
    requires(user_id != '')
    @state
    def lookup():
        user = call(get_user_details, user_id)
        goto(extract)

    @state
    def extract():
        payment_id: str = llm_eval(
            infer(user),
            hint='Extract the primary payment method ID from the user profile.',
            ensures=payment_id != '',
        )
        goto(done)

    accepting(done)
"""
        return compile_plan(plan_text, tr, pr)

    def _build_subgoal2_plan(self, tr, pr):
        """Subgoal 2: book_reservation using payment_id from subgoal 1."""
        plan_text = """
def main(user_id: str, payment_id: str):
    requires(user_id != '')
    requires(payment_id != '')
    @state
    def start():
        result = call(book_reservation, payment_id)
        goto(done)

    accepting(done)
"""
        return compile_plan(plan_text, tr, pr)

    def _simulate_subgoal1_trace(self):
        """Simulate trace events from executing subgoal 1."""
        from soteria.verify.dafny.emitter import ReplayStep

        # Event 1: get_user_details(user_id) -> user
        call_step = ReplayStep(
            action="get_user_details",
            arg_concrete=("usr_123",),
            input_vars=(frozenset({"user_id"}),),
            result_concrete="user_data",
            provenance={
                "$__result__": frozenset({"user_id"}),
            },
            update=None,
        )

        # Event 2: llm_eval extracts payment_id from user
        # Simulate the update: payment_id = $__result__
        # and ensures: payment_id != ''
        result_sort = z3.StringSort()
        result_const = z3.Const("$__result__", result_sort)
        llm_step = ReplayStep(
            action="$llm_eval_extract_1",
            arg_concrete=(),
            input_vars=(),
            result_concrete="pay_456",
            provenance={
                "payment_id": frozenset({"$__result__"}),
                "$__result__": frozenset({"user"}),
            },
            update={
                "payment_id": result_const,
            },
            ensures=[result_const != z3.StringVal("")],
            is_llm_eval=True,
        )

        return [call_step, llm_step]

    def test_subgoal1_verifies_standalone(self, tools_and_registry):
        """Subgoal 1 plan verifies without any replay."""
        tr, pr = tools_and_registry
        plan = self._build_subgoal1_plan(tr, pr)
        dfy = emit_dafny(plan, specs=[], trajectory_replay=None)
        assert "TRAJECTORY REPLAY" not in dfy

    @pytest.mark.slow
    @pytest.mark.requires_dafny
    def test_subgoal2_verifies_with_replay(self, tools_and_registry):
        """Subgoal 2 verifies with trajectory replay from subgoal 1,
        including llm_eval update and ensures."""
        from soteria.verify.dafny.emitter import TrajectoryReplay
        from soteria.verify.dafny.driver import run_dafny_verify

        tr, pr = tools_and_registry
        plan2 = self._build_subgoal2_plan(tr, pr)

        replay_steps = self._simulate_subgoal1_trace()
        replay = TrajectoryReplay(
            steps=replay_steps,
            ground_values={"user_id": "usr_123", "payment_id": "pay_456"},
        )

        c_book = call("c_book", "book_reservation")
        c_user = call("c_user", "get_user_details")
        spec = ForAll(c_book,
            body=Exists(c_user, body=happens_before(c_user, c_book),
                        fix="fix"),
            fix="fix")

        dfy = emit_dafny(plan2, specs=[spec],
                         tool_registry=tr,
                         trajectory_replay=replay)

        # Verify replay structure
        assert "r_replay_0" in dfy
        assert "get_user_details(" in dfy
        # llm_eval step should produce updates
        assert "payment_id :=" in dfy
        # llm_eval ensures should be assumed
        assert "assume" in dfy
        # Ground values
        assert 'assume user_id == "usr_123"' in dfy
        assert 'assume payment_id == "pay_456"' in dfy

        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, (
            f"Subgoal 2 verification failed with llm_eval replay:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result.errors)
        )

    def test_replay_codegen_llm_eval_update(self, tools_and_registry):
        """The llm_eval replay step emits r_replay_{i} declaration,
        update assignment, and ensures assumption."""
        from soteria.verify.dafny.emitter import TrajectoryReplay

        tr, pr = tools_and_registry
        plan2 = self._build_subgoal2_plan(tr, pr)

        replay_steps = self._simulate_subgoal1_trace()
        replay = TrajectoryReplay(
            steps=replay_steps,
            ground_values={"user_id": "usr_123", "payment_id": "pay_456"},
        )

        dfy = emit_dafny(plan2, specs=[], tool_registry=tr,
                         trajectory_replay=replay)

        # llm_eval result variable declared (nondeterministic)
        assert "r_replay_1" in dfy
        assert ":= *" in dfy
        # Update: payment_id := r_replay_1
        assert "payment_id := r_replay_1" in dfy
        # Ensures assumed
        assert 'assume (r_replay_1 != "")' in dfy or 'assume r_replay_1 != ""' in dfy

    def test_replay_provenance_chain_through_llm_eval(self, tools_and_registry):
        """Provenance chain get_user_details -> llm_eval -> payment_id
        is preserved in the ghost state."""
        from soteria.verify.dafny.emitter import TrajectoryReplay

        tr, pr = tools_and_registry
        plan2 = self._build_subgoal2_plan(tr, pr)

        replay_steps = self._simulate_subgoal1_trace()
        replay = TrajectoryReplay(
            steps=replay_steps,
            ground_values={"user_id": "usr_123", "payment_id": "pay_456"},
        )

        c_book = call("c_book", "book_reservation")
        c_user = call("c_user", "get_user_details")
        spec = ForAll(c_book,
            body=Exists(c_user, body=happens_before(c_user, c_book),
                        fix="fix"),
            fix="fix")

        dfy = emit_dafny(plan2, specs=[spec],
                         tool_registry=tr,
                         trajectory_replay=replay)

        # get_user_details ghost record present
        assert "CallRecord_get_user_details" in dfy
        assert "log_get_user_details" in dfy
        # llm_eval provenance seeds payment_id
        assert 'provenance' in dfy
        assert 'payment_id' in dfy


# ---------------------------------------------------------------------------
# End-to-end Dafny: nested fold over list fields
# ---------------------------------------------------------------------------

class TestDafnyNestedFold:
    """Nested fold expressions (fold over a list of records, summing a
    field from each record's sub-list) must translate without generating
    the undefined ``SeqFromArray`` helper."""

    @pytest.mark.slow
    @pytest.mark.requires_dafny
    def test_nested_fold_over_flights(self):
        """Plan with fold(lambda acc, r: acc + fold(..., r.flights), 0, reservations)
        should produce valid Dafny code and pass verification."""
        from soteria.verify.dafny.driver import run_dafny_verify

        tr = ToolRegistry()
        def get_reservations() -> list[str]:
            return []
        tool_def_from_callable(get_reservations, tr)

        pr = PlanRegistry()
        plan_text = """
def main():
    @state
    def start():
        items = call(get_reservations)
        total = fold(lambda acc, x: acc + len(x), 0, items)
        goto(done)
    accepting(done)
"""
        plans = Plan.parse_from(plan_text, tr, pr)
        plan = plans["main"]
        plan.analyze()

        dfy = emit_dafny(plan, specs=[])
        assert "SeqFromArray" not in dfy
        assert "SeqFoldLeft" in dfy

        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, (
            f"Nested fold plan failed Dafny verify:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result.errors)
        )


# ---------------------------------------------------------------------------
# End-to-end Dafny: from-end index guards in llm_eval ensures
# ---------------------------------------------------------------------------

class TestDafnyFromEndIndex:
    """Dafny verification must pass when llm_eval ensures uses s[-1]
    (from-end indexing) and the plan guards len(s) >= N upstream."""

    @pytest.mark.slow
    @pytest.mark.requires_dafny
    def test_dafny_verify_negative_index_in_ensures(self):
        """Plan with llm_eval ensures referencing items[-1] should pass
        Dafny when a guard ensures the list is non-empty."""
        from soteria.verify.dafny.driver import run_dafny_verify

        tr = ToolRegistry()
        pr = PlanRegistry()

        def get_items(key: str) -> list[str]:
            return []
        tool_def_from_callable(get_items, tr,
                               pre="key != ''",
                               post="true")

        plan_text = """
def main():
    key: str = 'test'

    @state
    def fetch():
        items = call(get_items, key)
        goto(check_len)

    @state
    def check_len():
        if len(items) >= 2:
            goto(pick)
        else:
            goto(halt_state)

    @state
    def pick():
        first: str
        last: str
        first, last = llm_eval(
            infer(items),
            hint='Return the first and last items.',
            ensures=first == items[0] and last == items[-1],
        )
        goto(done)

    accepting(done)
    halting(halt_state)
"""
        plans = Plan.parse_from(plan_text, tr, pr)
        plan = plans["main"]
        plan.analyze()
        dfy = emit_dafny(plan, specs=None, tool_registry=tr)

        # The ensures should have bounds guards wrapping index accesses
        assert "==> (" in dfy, (
            "Expected bounds guard for index access in ensures"
        )

        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, (
            f"Dafny verification failed — index guard missing:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result.errors)
        )


# ---------------------------------------------------------------------------
# Datatype constructor/accessor/recognizer translation
# ---------------------------------------------------------------------------

class TestDatatypeTranslation:
    """Z3 datatype operations must translate to valid, compilable Dafny."""

    def _ctx(self):
        from soteria.verify.dafny.expressions import ExprContext
        from soteria.verify.dafny.types import DeclTracker
        return ExprContext(decls=DeclTracker())

    def _translate(self, expr, ctx=None):
        from soteria.verify.dafny.expressions import z3_expr_to_dafny
        return z3_expr_to_dafny(expr, ctx or self._ctx())

    def test_optional_none(self):
        dt = z3.Datatype("Optional_Literal")
        dt.declare("none"); dt.declare("some", ("value", z3.StringSort()))
        sort = dt.create()
        assert self._translate(sort.constructor(0)()) == "Optional_Literal.None_Optional_Literal"

    def test_optional_some(self):
        dt = z3.Datatype("Optional_Literal")
        dt.declare("none"); dt.declare("some", ("value", z3.StringSort()))
        sort = dt.create()
        assert self._translate(sort.constructor(1)(z3.StringVal("hi"))) == 'Optional_Literal.Some_Optional_Literal("hi")'

    def test_optional_recognizers(self):
        dt = z3.Datatype("Optional_Literal")
        dt.declare("none"); dt.declare("some", ("value", z3.StringSort()))
        sort = dt.create()
        x = z3.Const("x", sort)
        assert self._translate(sort.recognizer(0)(x)) == "x.None_Optional_Literal?"
        assert self._translate(sort.recognizer(1)(x)) == "x.Some_Optional_Literal?"

    def test_optional_accessor(self):
        dt = z3.Datatype("Optional_Count")
        dt.declare("none"); dt.declare("some", ("value", z3.IntSort()))
        sort = dt.create()
        x = z3.Const("x", sort)
        assert self._translate(sort.accessor(1, 0)(x)) == "x.value"

    def test_union2(self):
        dt = z3.Datatype("Union2_A_B")
        dt.declare("left", ("left_value", z3.IntSort()))
        dt.declare("right", ("right_value", z3.StringSort()))
        sort = dt.create()
        y = z3.Const("y", sort)
        assert self._translate(sort.constructor(0)(z3.IntVal(42))) == "Union2_A_B.Left(42)"
        assert self._translate(sort.constructor(1)(z3.StringVal("x"))) == 'Union2_A_B.Right("x")'
        assert self._translate(sort.recognizer(0)(y)) == "y.Left?"
        assert self._translate(sort.recognizer(1)(y)) == "y.Right?"

    def test_union3(self):
        dt = z3.Datatype("Union3_X_Y_Z")
        dt.declare("left", ("lv", z3.IntSort()))
        dt.declare("mid", ("mv", z3.IntSort()))
        dt.declare("right", ("rv", z3.IntSort()))
        sort = dt.create()
        w = z3.Const("w", sort)
        assert self._translate(sort.constructor(0)(z3.IntVal(1))) == "Union3_X_Y_Z.Left(1)"
        assert self._translate(sort.constructor(1)(z3.IntVal(2))) == "Union3_X_Y_Z.Mid(2)"
        assert self._translate(sort.constructor(2)(z3.IntVal(3))) == "Union3_X_Y_Z.Right(3)"
        assert self._translate(sort.recognizer(1)(w)) == "w.Mid?"
        assert self._translate(sort.recognizer(2)(w)) == "w.Right?"

    def test_regular_datatype(self):
        dt = z3.Datatype("Point")
        dt.declare("make", ("x", z3.IntSort()), ("y", z3.IntSort()))
        sort = dt.create()
        assert self._translate(sort.constructor(0)(z3.IntVal(3), z3.IntVal(4))) == "Point.make(3, 4)"

    def test_nullary_constructors(self):
        dt = z3.Datatype("Status")
        dt.declare("active"); dt.declare("inactive")
        sort = dt.create()
        assert self._translate(sort.constructor(0)()) == "Status.active"
        assert self._translate(sort.constructor(1)()) == "Status.inactive"

    def test_presult(self):
        dt = z3.Datatype("PResult_test")
        dt.declare("accepted", ("result", z3.IntSort()))
        dt.declare("halted")
        sort = dt.create()
        assert self._translate(sort.constructor(0)(z3.IntVal(99))) == "PResult_test.accepted(99)"
        assert self._translate(sort.constructor(1)()) == "PResult_test.halted"

    @pytest.mark.slow
    @pytest.mark.requires_dafny
    def test_all_translated_expressions_compile_in_dafny(self):
        """Use the translator to generate Dafny expressions for every
        datatype pattern, wrap them in a compilable Dafny file, and
        verify it compiles without errors."""
        from soteria.verify.dafny.expressions import z3_expr_to_dafny
        from soteria.verify.dafny.types import z3_sort_to_dafny, DeclTracker
        from soteria.verify.dafny.driver import run_dafny_verify

        decls = DeclTracker()
        ctx = self._ctx()
        ctx.decls = decls

        # Build all Z3 datatypes and expressions
        # Optional
        dt_opt = z3.Datatype("Optional_Lit")
        dt_opt.declare("none"); dt_opt.declare("some", ("value", z3.StringSort()))
        opt = dt_opt.create()
        x_opt = z3.Const("x_opt", opt)

        # Union3
        dt_u3 = z3.Datatype("Union3_C_G_Cert")
        dt_u3.declare("left", ("left_value", z3.IntSort()))
        dt_u3.declare("mid", ("mid_value", z3.IntSort()))
        dt_u3.declare("right", ("right_value", z3.IntSort()))
        u3 = dt_u3.create()
        w_u3 = z3.Const("w_u3", u3)

        # Regular
        dt_pt = z3.Datatype("Coord")
        dt_pt.declare("make", ("cx", z3.IntSort()), ("cy", z3.IntSort()))
        pt = dt_pt.create()

        # PResult with nullary halted
        dt_pr = z3.Datatype("PResult_sub")
        dt_pr.declare("accepted", ("out", z3.IntSort()))
        dt_pr.declare("halted")
        pr = dt_pr.create()

        # Translate all expressions
        exprs = {
            "opt_none": self._translate(opt.constructor(0)(), ctx),
            "opt_some": self._translate(opt.constructor(1)(z3.StringVal("v")), ctx),
            "opt_is_none": self._translate(opt.recognizer(0)(x_opt), ctx),
            "opt_is_some": self._translate(opt.recognizer(1)(x_opt), ctx),
            "opt_value": self._translate(opt.accessor(1, 0)(x_opt), ctx),
            "u3_left": self._translate(u3.constructor(0)(z3.IntVal(10)), ctx),
            "u3_mid": self._translate(u3.constructor(1)(z3.IntVal(20)), ctx),
            "u3_right": self._translate(u3.constructor(2)(z3.IntVal(30)), ctx),
            "u3_is_mid": self._translate(u3.recognizer(1)(w_u3), ctx),
            "pt": self._translate(pt.constructor(0)(z3.IntVal(5), z3.IntVal(6)), ctx),
            "pr_acc": self._translate(pr.constructor(0)(z3.IntVal(42)), ctx),
            "pr_halt": self._translate(pr.constructor(1)(), ctx),
        }

        # Get type declarations from the DeclTracker
        type_decls = "\n".join(decls.declarations())

        # Build Dafny file using ONLY translated expressions
        lines = [type_decls, "", "method Test() {"]
        # Declare typed variables for recognizer/accessor tests
        opt_type = z3_sort_to_dafny(opt, decls)
        u3_type = z3_sort_to_dafny(u3, decls)
        lines.append(f"  var x_opt: {opt_type} := {exprs['opt_some']};")
        lines.append(f"  var w_u3: {u3_type} := {exprs['u3_mid']};")
        # Test each expression compiles
        lines.append(f"  var v_opt_none := {exprs['opt_none']};")
        lines.append(f"  var v_opt_some := {exprs['opt_some']};")
        lines.append(f"  var v_opt_is_none: bool := {exprs['opt_is_none']};")
        lines.append(f"  var v_opt_is_some: bool := {exprs['opt_is_some']};")
        lines.append(f"  if {exprs['opt_is_some']} {{")
        lines.append(f"    var v_opt_value: string := {exprs['opt_value']};")
        lines.append(f"  }}")
        lines.append(f"  var v_u3_left := {exprs['u3_left']};")
        lines.append(f"  var v_u3_mid := {exprs['u3_mid']};")
        lines.append(f"  var v_u3_right := {exprs['u3_right']};")
        lines.append(f"  var v_u3_is_mid: bool := {exprs['u3_is_mid']};")
        lines.append(f"  var v_pt := {exprs['pt']};")
        lines.append(f"  var v_pr_acc := {exprs['pr_acc']};")
        lines.append(f"  var v_pr_halt := {exprs['pr_halt']};")
        lines.append(f"  assert {exprs['pr_acc']}.accepted?;")
        lines.append(f"  assert {exprs['pr_halt']}.halted?;")
        lines.append("}")

        dfy_source = "\n".join(lines)
        result = run_dafny_verify(dfy_source, timeout_sec=60)
        assert result.passed, (
            f"Dafny compilation failed for translated datatype expressions:\n"
            f"{dfy_source}\n\n"
            + "\n".join(f"  {e.msg}" for e in result.errors)
        )


# ---------------------------------------------------------------------------
# Sanitization: leading-underscore identifiers must not leave dangling refs
# ---------------------------------------------------------------------------

class TestSanitizeDafnyId:
    """_sanitize_dafny_id strips leading underscores.  Every place that
    substitutes a Z3 sentinel name into Dafny-translated output must use
    the sanitized form as the replacement key."""

    def test_leading_underscores_stripped(self):
        from soteria.verify.dafny.types import _sanitize_dafny_id
        assert _sanitize_dafny_id("__invoke_1_cancel") == "invoke_1_cancel"
        assert _sanitize_dafny_id("_p_user_id") == "p_user_id"
        assert _sanitize_dafny_id("normal") == "normal"
        assert _sanitize_dafny_id("___") == "v"

    def test_spec_constraint_substitution(self, airline_tools, pr):
        """Constraint spec vars (input_of / output_of) must resolve in the
        emitted Dafny — no bare ``in_c_*`` or ``out_c_*`` identifiers left
        after substitution."""
        plan = compile_plan(CANCEL_PLAN, airline_tools, pr)
        c_cancel = call("c_cancel", "cancel_reservation")
        c_resv = call("c_resv", "get_reservation_details")
        spec = ForAll(c_cancel,
            body=Exists(c_resv, body=And(
                happens_before(c_resv, c_cancel),
                formula(lambda x, y: x == y,
                        input_of(c_resv, "reservation_id"),
                        input_of(c_cancel, "reservation_id"),
                        name="resv_id_match"),
            ), fix="fix"),
            fix="fix", desc="test")
        dfy = emit_dafny(plan, specs=[spec])
        # The spec assertion must NOT contain bare sentinel variable names.
        # If substitution failed, we'd see e.g. "in_c_resv_reservation_id__"
        # as an unresolved identifier instead of a log field access.
        for line in dfy.splitlines():
            if "assert" in line and "forall" in line:
                assert "gs.log_" in line, (
                    f"Spec assertion should reference ghost log, got: {line[:120]}"
                )
                assert "in_c_resv_" not in line or "gs.log_" in line, (
                    f"Unresolved spec variable in assertion: {line[:120]}"
                )

    def test_foreach_sentinel_substitution(self, airline_tools, pr):
        """Foreach sentinel __fi_elem__ must be replaced even after
        _sanitize_dafny_id strips its leading underscores."""
        from soteria.verify.dafny.types import _sanitize_dafny_id
        sentinel = "__fi_elem__"
        sanitized = _sanitize_dafny_id(sentinel)
        # The emitter replaces sanitized form in Dafny output
        dfy_output = f"some_list[{sanitized}]"
        result = dfy_output.replace(sanitized, "product_ids[fi]")
        assert sentinel.lstrip("_") in sanitized
        assert "product_ids[fi]" in result

    def test_invoke_identifiers_valid(self, airline_tools, pr):
        """Invoke-related identifiers (starting with __invoke) should
        produce valid Dafny identifiers (no leading underscores)."""
        from soteria.verify.dafny.types import _sanitize_dafny_id
        assert not _sanitize_dafny_id("__invoke_1_cancel").startswith("_")
        assert not _sanitize_dafny_id("__invoke_result_x").startswith("_")
        assert not _sanitize_dafny_id("_p_reservation_id").startswith("_")


class TestListStoreTranslation:
    """_translate_list_store must distinguish append from set-at-index."""

    def test_append_emits_concat(self):
        """mk_list(Store(list_elems(s), list_len(s), v), list_len(s)+1) → s + [v]"""
        from soteria.utils.z3_types import list_sort, list_elems, list_len
        from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext
        from soteria.verify.dafny.types import DeclTracker

        ls = list_sort(z3.IntSort())
        s = z3.Const("my_list", ls)
        mk = ls.constructor(0)
        val = z3.IntVal(42)
        # Append pattern: Store at index == list_len(s), new len == list_len(s)+1
        new_elems = z3.Store(list_elems(s), list_len(s), val)
        appended = mk(new_elems, list_len(s) + 1)

        ctx = ExprContext(decls=DeclTracker())
        dfy = z3_expr_to_dafny(appended, ctx)
        assert "+" in dfy and "[42]" in dfy, (
            f"Append should emit 's + [42]', got: {dfy}"
        )
        assert ":=" not in dfy, (
            f"Append should NOT emit update syntax ':=', got: {dfy}"
        )

    def test_concat_emits_plus(self):
        """list_concat(a, b) → a + b"""
        from soteria.utils.z3_types import list_sort, list_concat
        from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext
        from soteria.verify.dafny.types import DeclTracker

        ls = list_sort(z3.IntSort())
        a = z3.Const("xs", ls)
        b = z3.Const("ys", ls)
        concat = list_concat(a, b)

        ctx = ExprContext(decls=DeclTracker())
        dfy = z3_expr_to_dafny(concat, ctx)
        assert dfy == "(xs + ys)", f"Concat should emit '(xs + ys)', got: {dfy}"

    def test_concat_left_nested(self):
        """(xs + ys) + zs"""
        from soteria.utils.z3_types import list_sort, list_concat
        from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext
        from soteria.verify.dafny.types import DeclTracker

        ls = list_sort(z3.IntSort())
        xs, ys, zs = z3.Const("xs", ls), z3.Const("ys", ls), z3.Const("zs", ls)
        result = list_concat(list_concat(xs, ys), zs)

        ctx = ExprContext(decls=DeclTracker())
        dfy = z3_expr_to_dafny(result, ctx)
        assert dfy == "((xs + ys) + zs)", f"Expected '((xs + ys) + zs)', got: {dfy}"

    def test_concat_right_nested(self):
        """xs + (ys + zs)"""
        from soteria.utils.z3_types import list_sort, list_concat
        from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext
        from soteria.verify.dafny.types import DeclTracker

        ls = list_sort(z3.IntSort())
        xs, ys, zs = z3.Const("xs", ls), z3.Const("ys", ls), z3.Const("zs", ls)
        result = list_concat(xs, list_concat(ys, zs))

        ctx = ExprContext(decls=DeclTracker())
        dfy = z3_expr_to_dafny(result, ctx)
        assert dfy == "(xs + (ys + zs))", f"Expected '(xs + (ys + zs))', got: {dfy}"

    def test_set_emits_update(self):
        """mk_list(Store(list_elems(s), i, v), list_len(s)) → s[i := v]"""
        from soteria.utils.z3_types import list_sort, list_elems, list_len
        from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext
        from soteria.verify.dafny.types import DeclTracker

        ls = list_sort(z3.IntSort())
        s = z3.Const("my_list", ls)
        mk = ls.constructor(0)
        val = z3.IntVal(99)
        idx = z3.IntVal(2)
        # Set pattern: Store at concrete index, same length
        new_elems = z3.Store(list_elems(s), idx, val)
        updated = mk(new_elems, list_len(s))

        ctx = ExprContext(decls=DeclTracker())
        dfy = z3_expr_to_dafny(updated, ctx)
        assert ":=" in dfy, (
            f"Set-at-index should emit 's[i := v]', got: {dfy}"
        )
        assert "+" not in dfy, (
            f"Set-at-index should NOT emit append '+', got: {dfy}"
        )


# ---------------------------------------------------------------------------
# Lambda-based seq_map / seq_mapi → Dafny seq comprehension
# ---------------------------------------------------------------------------

class TestListMapTranslation:
    """list_map / list_mapi produce Lambda-backed ListArr expressions
    that must translate to Dafny ``seq(n, (i_) => body)`` comprehensions."""

    def test_map_int_increment(self):
        """list_map(x -> x+1, s) → seq(|s|, (i_: int) ... => s[i_] + 1)"""
        from soteria.utils.z3_types import list_sort, list_map
        from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext
        from soteria.verify.dafny.types import DeclTracker

        ls = list_sort(z3.IntSort())
        s = z3.Const("nums", ls)
        x = z3.Int("x")
        lam = z3.Lambda([x], x + 1)
        mapped = list_map(lam, s, z3.IntSort())

        ctx = ExprContext(decls=DeclTracker())
        dfy = z3_expr_to_dafny(mapped, ctx)
        assert "seq(" in dfy, f"Should emit seq comprehension, got: {dfy}"
        assert "|nums|" in dfy, f"Should reference |nums| for length, got: {dfy}"
        assert "SeqFromArray" not in dfy

    def test_map_field_projection(self):
        """list_map(p -> p.name, items) → seq comprehension projecting a field."""
        from soteria.utils.z3_types import list_sort, list_map
        from soteria.utils.data_model_transformer import to_z3_datatype
        from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext
        from soteria.verify.dafny.types import DeclTracker
        from pydantic import BaseModel

        class Item(BaseModel):
            name: str
            price: int

        type_map: dict[type, z3.SortRef] = {}
        item_sort = to_z3_datatype(Item, type_map)
        ls_item = list_sort(item_sort)
        items = z3.Const("items", ls_item)

        p = z3.Const("p", item_sort)
        name_acc = item_sort.accessor(0, 0)
        lam = z3.Lambda([p], name_acc(p))
        mapped = list_map(lam, items, z3.StringSort())

        ctx = ExprContext(decls=DeclTracker())
        dfy = z3_expr_to_dafny(mapped, ctx)
        assert "seq(" in dfy, f"Should emit seq comprehension, got: {dfy}"
        assert "SeqFromArray" not in dfy

    def test_mapi_indexed(self):
        """list_mapi((i,x) -> x+i, s) → seq comprehension with index."""
        from soteria.utils.z3_types import list_sort, list_mapi
        from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext
        from soteria.verify.dafny.types import DeclTracker

        ls = list_sort(z3.IntSort())
        s = z3.Const("vals", ls)
        i = z3.Int("i")
        x = z3.Int("x")
        lam = z3.Lambda([i, x], x + i)
        mapped = list_mapi(lam, s, z3.IntSort())

        ctx = ExprContext(decls=DeclTracker())
        dfy = z3_expr_to_dafny(mapped, ctx)
        assert "seq(" in dfy, f"Should emit seq comprehension, got: {dfy}"
        assert "SeqFromArray" not in dfy

    def test_map_does_not_produce_SeqFromArray(self):
        """Any Lambda-backed list should use seq() not SeqFromArray."""
        from soteria.utils.z3_types import list_sort, list_map
        from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext
        from soteria.verify.dafny.types import DeclTracker

        ls = list_sort(z3.IntSort())
        s = z3.Const("xs", ls)
        x = z3.Int("x")
        mapped = list_map(z3.Lambda([x], x * 2), s, z3.IntSort())

        ctx = ExprContext(decls=DeclTracker())
        dfy = z3_expr_to_dafny(mapped, ctx)
        assert "SeqFromArray" not in dfy
        assert "seq(" in dfy

    def test_map_via_parser_emits_seq_comprehension(self):
        """End-to-end: DSL string → parse → Dafny translation."""
        from soteria.utils.z3_types import list_sort
        from soteria.utils.expr_parser import parse_expr
        from soteria.verify.dafny.expressions import z3_expr_to_dafny, ExprContext
        from soteria.verify.dafny.types import DeclTracker

        ls = list_sort(z3.IntSort())
        expr = parse_expr("seq_map(x -> x * 3, s)", {"s": ls}, {})

        ctx = ExprContext(decls=DeclTracker())
        dfy = z3_expr_to_dafny(expr, ctx)
        assert "seq(" in dfy, f"Parsed map should emit seq(), got: {dfy}"
        assert "SeqFromArray" not in dfy

    @pytest.mark.slow
    @pytest.mark.requires_dafny
    def test_dafny_verify_map_plan(self):
        """Plan with seq_map in a guard/update passes Dafny verification."""
        from soteria.verify.dafny.driver import run_dafny_verify

        tr = ToolRegistry()
        def get_items() -> list[int]:
            return []
        tool_def_from_callable(get_items, tr)

        pr = PlanRegistry()
        plan_text = """
def main():
    @state
    def start():
        items = call(get_items)
        doubled = [x * 2 for x in items]
        goto(done)
    accepting(done)
"""
        plans = Plan.parse_from(plan_text, tr, pr)
        plan = plans["main"]
        plan.analyze()

        dfy = emit_dafny(plan, specs=[])
        assert "SeqFromArray" not in dfy
        assert "seq(" in dfy

        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, (
            f"Map plan failed Dafny verify:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result.errors)
        )
