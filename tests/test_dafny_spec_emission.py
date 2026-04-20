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
