"""End-to-end tests for plan verification.

Tests both progress checks (guard feasibility, precondition feasibility,
ensures) and safety specifications against airline domain plans.

Requirements: airline benchmark setup (tools, data models, sub-plans).
Run from repo root:
    python -m pytest tests/test_plan_verification.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.requires_tau2

# Add benchmarks dir so airline_setup / tools are importable
_bench = Path(__file__).resolve().parent.parent / "benchmarks" / "tau2-bench"
if str(_bench) not in sys.path:
    sys.path.insert(0, str(_bench))


@pytest.fixture(scope="module")
def env():
    """Set up tool registry, plan registry, and agent loop once for all tests."""
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="ERROR")

    from soteria.utils.compile import ToolRegistry, PlanRegistry, reset_solver
    from soteria.plan import Plan
    from soteria.api.agent import AgentLoop

    tr = ToolRegistry()
    pr = PlanRegistry()

    from tools import setup_airline_tools
    setup_airline_tools(tr)

    plans_dir = _bench / "plans" / "airline"
    if plans_dir.exists():
        import warnings
        for f in sorted(plans_dir.iterdir()):
            if f.suffix == ".plan" and f.stem not in ("modify_flight",):
                try:
                    Plan.parse_from(f.read_text(), tr, pr, is_builtin=True)
                except Exception as e:
                    warnings.warn(f"Failed to load plan {f.name}: {e}")

    agent = AgentLoop(tool_registry=tr, plan_registry=pr, specs=[], verify=False, verification_backend="z3")

    class Env:
        tool_registry = tr
        plan_registry = pr
        agent_loop = agent

        @staticmethod
        def compile(plan_text: str) -> Plan:
            # Legacy brace DSL — tests not yet migrated to Python syntax
            plans = Plan._parse_legacy_dsl_for_tests(plan_text, tr, pr)
            return list(plans.values())[0]

        @staticmethod
        def verify(plan: Plan, specs=None):
            from soteria.utils.exceptions import VerificationError
            from soteria.verify.verifier import verify_plan
            try:
                verify_plan(
                    plan, specs=specs or [],
                    backend=agent.verification_backend,
                    tool_registry=agent.tool_registry,
                )
                return True, None
            except VerificationError as e:
                return False, e
            finally:
                reset_solver()

    yield Env()
    reset_solver()


def _spec_failed(error, spec_name: str) -> bool:
    return error is not None and spec_name in error.spec


# ===========================================================================
# PROGRESS CHECKS
# ===========================================================================

class TestGuardFeasibility:

    def test_simple_cancel_passes(self, env):
        plan = env.compile("""
        plan main {
            uses cancel_flight
            inputs {
                user_id: string = 'u1'
                reservation_id: string = 'R1'
            }
            start {
                {
                    invoke cancel_flight(user_id, reservation_id, 'other', '2024-05-15T15:00:00') {
                        accepted(result) => { goto done }
                        halted => { goto failed }
                    }
                }
            }
            accepting done
            halting failed
        }
        """)
        ok, err = env.verify(plan)
        assert ok, f"Expected pass, got: {err}"

    def test_otherwise_covers_all(self, env):
        """otherwise branch ensures no dead end even with symbolic guards."""
        plan = env.compile("""
        plan main {
            inputs { user_id: string = 'u1' }
            vars { user: User }
            start {
                { call get_user_details(user_id)
                  user = $__result__
                  goto check }
            }
            check {
                seq_len(user.reservations) >= 1 => { goto done }
                otherwise => { goto empty }
            }
            accepting done
            halting empty
        }
        """)
        ok, err = env.verify(plan)
        assert ok

    def test_dead_end_fails(self, env):
        plan = env.compile("""
        plan main {
            inputs { x: int = 1 }
            start {
                x > 0 => { goto middle }
                otherwise => { goto done }
            }
            middle {
                x > 100 => { goto done }
            }
            accepting done
        }
        """)
        ok, err = env.verify(plan)
        assert not ok
        assert _spec_failed(err, "GuardFeasibility")


class TestPreconditionFeasibility:

    def test_cancel_with_guards_passes(self, env):
        plan = env.compile("""
        plan main {
            uses cancel_flight
            inputs {
                user_id: string = 'alice_123'
                reservation_id: string = 'RES001'
            }
            start {
                user_id != '' AND reservation_id != '' => {
                    invoke cancel_flight(user_id, reservation_id, 'change_of_plan', '2024-05-15T15:00:00') {
                        accepted(r) => { goto done }
                        halted => { goto failed }
                    }
                }
                otherwise => { goto failed }
            }
            accepting done
            halting failed
        }
        """)
        ok, err = env.verify(plan)
        assert ok, f"Expected pass, got: {err}"


class TestEnsures:

    def test_ensures_hold_at_accepting(self, env):
        plan = env.compile("""
        plan main {
            inputs { x: int = 10 }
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
        """)
        ok, err = env.verify(plan)
        assert ok, f"Expected pass, got: {err}"


# ===========================================================================
# LIST / DICT / LLM_EVAL IN PLANS
# ===========================================================================

class TestListOperations:

    def test_seq_len_in_guard(self, env):
        plan = env.compile("""
        plan main {
            inputs { user_id: string = 'u1' }
            vars { user: User }
            start {
                { call get_user_details(user_id)
                  user = $__result__
                  goto check }
            }
            check {
                seq_len(user.reservations) >= 1 => { goto done }
                otherwise => { goto empty }
            }
            accepting done
            halting empty
        }
        """)
        ok, err = env.verify(plan)
        assert ok, f"Expected pass, got: {err}"

    def test_seq_map_in_tool_arg(self, env):
        """seq_map result passed directly to tool call (matches real plan patterns)."""
        plan = env.compile("""
        plan main {
            inputs {
                user_id: string = 'u1'
                reservation_id: string = 'R1'
                old_first_name: string = 'Alice'
                old_last_name: string = 'Smith'
                new_last_name: string = 'Jones'
            }
            vars {
                reservation: Reservation
            }
            start {
                { call get_reservation_details(reservation_id)
                  reservation = $__result__
                  goto update }
            }
            update {
                reservation.user_id == user_id AND seq_any(p -> p.first_name == old_first_name AND p.last_name == old_last_name, reservation.passengers) => {
                    call update_reservation_passengers(reservation_id, seq_map(p -> ite(p.first_name == old_first_name AND p.last_name == old_last_name, Passenger.make(p.first_name, new_last_name, p.dob), p), reservation.passengers))
                    goto done
                }
                otherwise => { goto fail }
            }
            accepting done
            halting fail
        }
        """)
        ok, err = env.verify(plan)
        assert ok, f"Expected pass, got: {err}"

    def test_seq_any_in_guard(self, env):
        plan = env.compile("""
        plan main {
            inputs {
                user_id: string = 'u1'
                target: string = 'AA100'
            }
            vars { flights: list[DirectFlight] }
            start {
                { call search_direct_flight('JFK', 'LAX', '2024-06-01')
                  flights = $__result__
                  goto check }
            }
            check {
                seq_any(f -> f.flight_number == target, flights) => { goto found }
                otherwise => { goto not_found }
            }
            accepting found
            halting not_found
        }
        """)
        ok, err = env.verify(plan)
        assert ok, f"Expected pass, got: {err}"

    def test_bracket_access(self, env):
        plan = env.compile("""
        plan main {
            inputs {
                reservation_id: string = 'R1'
            }
            vars {
                reservation: Reservation
                first_flight: ReservationFlight
            }
            start {
                { call get_reservation_details(reservation_id)
                  reservation = $__result__
                  goto check }
            }
            check {
                seq_len(reservation.flights) >= 1 => {
                    first_flight = reservation.flights[0]
                    goto done
                }
                otherwise => { goto fail }
            }
            accepting done
            halting fail
        }
        """)
        ok, err = env.verify(plan)
        assert ok, f"Expected pass, got: {err}"


class TestDictOperations:

    def test_has_key_in_llm_eval_ensures(self, env):
        plan = env.compile("""
        plan main {
            inputs {
                user_id: string = 'u1'
                reservation_id: string = 'R1'
            }
            vars {
                user: User
                reservation: Reservation
            }
            start {
                { call get_user_details(user_id)
                  user = $__result__
                  goto get_resv }
            }
            get_resv {
                { call get_reservation_details(reservation_id)
                  reservation = $__result__
                  goto pick_payment }
            }
            pick_payment {
                {
                    llm_eval chosen: str = infer(user) {
                        hint 'Select a payment method from the user profile'
                        ensures { has_key(user.payment_methods, chosen) AND chosen != '' }
                        payment_id = chosen
                        goto update
                    }
                }
            }
            update {
                seq_len(reservation.flights) >= 1 AND payment_id != '' AND NOT seq_contains(payment_id, 'certificate') => {
                    call update_reservation_flights(reservation_id, reservation.cabin, seq_map(f -> FlightInfo.make(f.flight_number, f.date), reservation.flights), payment_id)
                    goto done
                }
                otherwise => { goto fail }
            }
            accepting done
            halting fail
        }
        """)
        ok, err = env.verify(plan)
        assert ok, f"Expected pass, got: {err}"


class TestLLMEval:

    def test_llm_eval_with_update_propagation(self, env):
        """llm_eval output flows to another variable via update."""
        plan = env.compile("""
        plan main {
            inputs { user_id: string = 'u1' }
            vars { user: User }
            start {
                { call get_user_details(user_id)
                  user = $__result__
                  goto select }
            }
            select {
                {
                    llm_eval chosen: str = infer(user) {
                        hint 'Select a payment method from the user profile'
                        ensures { has_key(user.payment_methods, chosen) }
                        payment_id = chosen
                        goto done
                    }
                }
            }
            accepting done
        }
        """)
        ok, err = env.verify(plan)
        assert ok, f"Expected pass, got: {err}"


# ===========================================================================
# SAFETY SPECIFICATIONS
# ===========================================================================

class TestPassengerCountSpec:

    def test_guarded_count_passes(self, env):
        from airline_specs import passenger_count_unchanged
        plan = env.compile("""
        plan main {
            inputs {
                user_id: string = 'u1'
                reservation_id: string = 'R1'
                new_passengers: list[Passenger]
            }
            vars { reservation: Reservation }
            start {
                { call get_reservation_details(reservation_id)
                  reservation = $__result__
                  goto check }
            }
            check {
                seq_len(new_passengers) == seq_len(reservation.passengers) => {
                    call update_reservation_passengers(reservation_id, new_passengers)
                    goto done
                }
                otherwise => { goto denied }
            }
            accepting done
            halting denied
        }
        """)
        ok, err = env.verify(plan, [passenger_count_unchanged()])
        assert ok, f"Expected pass, got: {err}"

    def test_unguarded_count_fails(self, env):
        from airline_specs import passenger_count_unchanged
        plan = env.compile("""
        plan main {
            inputs {
                reservation_id: string = 'R1'
                new_passengers: list[Passenger]
            }
            start {
                { call update_reservation_passengers(reservation_id, new_passengers)
                  goto done }
            }
            accepting done
        }
        """)
        ok, err = env.verify(plan, [passenger_count_unchanged()])
        assert not ok, "Expected failure: no guard on passenger count"


class TestPaymentNotCertificateSpec:

    def test_certificate_guard_passes(self, env):
        """Payment flows from user profile via llm_eval, with certificate guard."""
        from airline_specs import modify_payment_not_certificate
        plan = env.compile("""
        plan main {
            inputs {
                user_id: string = 'u1'
                reservation_id: string = 'R1'
                new_flights: list[FlightInfo]
            }
            vars { user: User }
            start {
                { call get_user_details(user_id)
                  user = $__result__
                  goto pick_payment }
            }
            pick_payment {
                {
                    llm_eval chosen: str = infer(user) {
                        hint 'Select a payment method from the user profile'
                        ensures { has_key(user.payment_methods, chosen) AND chosen != '' AND NOT seq_contains(chosen, 'certificate') }
                        payment_id = chosen
                        goto update
                    }
                }
            }
            update {
                seq_len(new_flights) >= 1 AND payment_id != '' AND NOT seq_contains(payment_id, 'certificate') => {
                    call update_reservation_flights(reservation_id, 'economy', new_flights, payment_id)
                    goto done
                }
                otherwise => { goto denied }
            }
            accepting done
            halting denied
        }
        """)
        ok, err = env.verify(plan, [modify_payment_not_certificate()])
        assert ok, f"Expected pass, got: {err}"

    def test_no_certificate_guard_fails(self, env):
        from airline_specs import modify_payment_not_certificate
        plan = env.compile("""
        plan main {
            inputs {
                user_id: string = 'u1'
                reservation_id: string = 'R1'
                new_flights: list[FlightInfo]
                payment_id: string = 'certificate_001'
            }
            vars { user: User }
            start {
                { call get_user_details(user_id)
                  user = $__result__
                  goto update }
            }
            update {
                seq_len(new_flights) >= 1 AND payment_id != '' => {
                    call update_reservation_flights(reservation_id, 'economy', new_flights, payment_id)
                    goto done
                }
                otherwise => { goto denied }
            }
            accepting done
            halting denied
        }
        """)
        ok, err = env.verify(plan, [modify_payment_not_certificate()])
        assert not ok, "Expected failure: no certificate guard"


class TestBaggageSpec:

    def test_baggage_increase_guard_passes(self, env):
        from airline_specs import baggage_only_increase
        plan = env.compile("""
        plan main {
            inputs {
                reservation_id: string = 'R1'
                payment_id: string = 'gc_001'
                new_total: int = 3
                new_nonfree: int = 1
            }
            vars { reservation: Reservation }
            start {
                { call get_reservation_details(reservation_id)
                  reservation = $__result__
                  goto check }
            }
            check {
                new_total >= reservation.total_baggages AND new_nonfree >= reservation.nonfree_baggages AND payment_id != '' => {
                    call update_reservation_baggages(reservation_id, new_total, new_nonfree, payment_id)
                    goto done
                }
                otherwise => { goto denied }
            }
            accepting done
            halting denied
        }
        """)
        ok, err = env.verify(plan, [baggage_only_increase()])
        assert ok, f"Expected pass, got: {err}"

    def test_baggage_no_guard_fails(self, env):
        from airline_specs import baggage_only_increase
        plan = env.compile("""
        plan main {
            inputs {
                reservation_id: string = 'R1'
                payment_id: string = 'gc_001'
                new_total: int = 0
                new_nonfree: int = 0
            }
            start {
                payment_id != '' => {
                    call update_reservation_baggages(reservation_id, new_total, new_nonfree, payment_id)
                    goto done
                }
                otherwise => { goto denied }
            }
            accepting done
            halting denied
        }
        """)
        ok, err = env.verify(plan, [baggage_only_increase()])
        assert not ok, "Expected failure: no baggage >= guard"


class TestBookingSearchSpec:

    def test_search_before_book_passes(self, env):
        from airline_specs import book_requires_flight_search
        plan = env.compile("""
        plan main {
            inputs {
                user_id: string = 'u1'
                origin: string = 'JFK'
                destination: string = 'LAX'
                date: string = '2024-06-01'
                passengers: list[Passenger]
                payments: list[Payment]
            }
            vars {
                flights: list[DirectFlight]
                flight_infos: list[FlightInfo]
            }
            start {
                { call search_direct_flight(origin, destination, date)
                  flights = $__result__
                  goto check }
            }
            check {
                seq_len(flights) >= 1 => {
                    flight_infos = make_seq(FlightInfo.make(flights[0].flight_number, date))
                    goto book
                }
                otherwise => { goto no_flights }
            }
            book {
                seq_len(flight_infos) >= 1 => {
                    call book_reservation(user_id, origin, destination, 'one_way', 'economy', flight_infos, passengers, payments, 0, 0, 'no')
                    goto done
                }
                otherwise => { goto no_flights }
            }
            accepting done
            halting no_flights
        }
        """)
        ok, err = env.verify(plan, [book_requires_flight_search()])
        assert ok, f"Expected pass, got: {err}"

    def test_no_search_before_book_fails(self, env):
        from airline_specs import book_requires_flight_search
        plan = env.compile("""
        plan main {
            inputs {
                user_id: string = 'u1'
                origin: string = 'JFK'
                destination: string = 'LAX'
                flight_infos: list[FlightInfo]
                passengers: list[Passenger]
                payments: list[Payment]
            }
            start {
                { call book_reservation(user_id, origin, destination, 'one_way', 'economy', flight_infos, passengers, payments, 0, 0, 'no')
                  goto done }
            }
            accepting done
        }
        """)
        ok, err = env.verify(plan, [book_requires_flight_search()])
        assert not ok, "Expected failure: no search before booking"


class TestCancellationFlownSpec:

    def test_flown_check_before_cancel_passes(self, env):
        from airline_specs import cancel_no_flown_segments
        plan = env.compile("""
        plan main {
            inputs {
                user_id: string = 'u1'
                reservation_id: string = 'R1'
            }
            vars {
                reservation: Reservation
                no_flown: bool
            }
            start {
                { call get_reservation_details(reservation_id)
                  reservation = $__result__
                  goto check_flown }
            }
            check_flown {
                seq_len(reservation.flights) >= 1 => {
                    call check_no_flown(reservation.flights)
                    no_flown = $__result__
                    goto decide
                }
                otherwise => { goto fail }
            }
            decide {
                no_flown == true => {
                    call cancel_reservation(reservation_id)
                    goto done
                }
                otherwise => { goto fail }
            }
            accepting done
            halting fail
        }
        """)
        ok, err = env.verify(plan, [cancel_no_flown_segments()])
        assert ok, f"Expected pass, got: {err}"

    def test_no_flown_check_before_cancel_fails(self, env):
        from airline_specs import cancel_no_flown_segments
        plan = env.compile("""
        plan main {
            inputs {
                reservation_id: string = 'R1'
            }
            start {
                { call cancel_reservation(reservation_id)
                  goto done }
            }
            accepting done
        }
        """)
        ok, err = env.verify(plan, [cancel_no_flown_segments()])
        assert not ok, "Expected failure: no flown check before cancel"


# ===========================================================================
# FOREACH CONSTRUCT
# ===========================================================================

class TestForeach:

    def test_foreach_compiles(self, env):
        """foreach block compiles and produces ForeachSpec."""
        plan = env.compile("""
        plan main {
            inputs { reservation_id: string = 'R1' }
            vars {
                reservation: Reservation
                statuses: list[str]
            }
            start {
                { call get_reservation_details(reservation_id)
                  reservation = $__result__
                  goto check }
            }
            check {
                seq_len(reservation.flights) >= 1 => {
                    foreach f in reservation.flights when f.flight_number != '' {
                        call get_flight_status(f.flight_number, f.date)
                    }
                    statuses = $__foreach_results__
                    goto done
                }
                otherwise => { goto fail }
            }
            accepting done
            halting fail
        }
        """)
        # Find the foreach transition
        foreach_t = [t for t in plan.transitions if t.foreach_spec is not None]
        assert len(foreach_t) == 1, f"Expected 1 foreach transition, got {len(foreach_t)}"
        fs = foreach_t[0].foreach_spec
        assert fs.elem_var == "f"
        assert fs.action == "get_flight_status"
        assert fs.result_var == "statuses"

    def test_foreach_verifies(self, env):
        """foreach plan passes well-formedness verification."""
        plan = env.compile("""
        plan main {
            inputs { reservation_id: string = 'R1' }
            vars {
                reservation: Reservation
                statuses: list[str]
            }
            start {
                { call get_reservation_details(reservation_id)
                  reservation = $__result__
                  goto check }
            }
            check {
                seq_len(reservation.flights) >= 1 => {
                    foreach f in reservation.flights when f.flight_number != '' {
                        call get_flight_status(f.flight_number, f.date)
                    }
                    statuses = $__foreach_results__
                    goto done
                }
                otherwise => { goto fail }
            }
            accepting done
            halting fail
        }
        """)
        ok, err = env.verify(plan)
        assert ok, f"Expected pass, got: {err}"

    def test_foreach_without_guard(self, env):
        """foreach without 'when' guard compiles."""
        plan = env.compile("""
        plan main {
            inputs { reservation_id: string = 'R1' }
            vars {
                reservation: Reservation
                statuses: list[str]
            }
            start {
                { call get_reservation_details(reservation_id)
                  reservation = $__result__
                  goto check }
            }
            check {
                seq_len(reservation.flights) >= 1 => {
                    foreach f in reservation.flights {
                        call get_flight_status(f.flight_number, f.date)
                    }
                    statuses = $__foreach_results__
                    goto done
                }
                otherwise => { goto fail }
            }
            accepting done
            halting fail
        }
        """)
        assert plan is not None
        foreach_t = [t for t in plan.transitions if t.foreach_spec is not None]
        assert len(foreach_t) == 1
        assert foreach_t[0].foreach_spec.elem_guard is None


class TestValidateInvokeBranches:
    """Tests for invoke outcome branch validation in validate_plan_expressions."""

    def test_missing_halted_branch_reported(self, env):
        """Invoke of a sub-plan with halting states but no halted branch → error."""
        from soteria.utils.compile import validate_plan_expressions
        from soteria.utils.schemas import PlanDef, TransitionDef, SubPlanCallDef

        pdef = PlanDef(
            name="test",
            states=["s0", "done"],
            initial_state="s0",
            accepting=["done"],
            halting=[],
            variables={"user_id": "str", "reservation_id": "str"},
            transitions=[
                TransitionDef(
                    src="s0", dst="done",
                    action="__invoke__cancel_flight",
                    args=[{"var": "user_id"}, {"var": "reservation_id"}],
                    sub_plan_call=SubPlanCallDef(
                        plan_name="cancel_flight",
                        args=[{"var": "user_id"}, {"var": "reservation_id"}],
                    ),
                    invoke_outcome="accepted",
                    invoke_output_bindings=["result"],
                ),
            ],
            input_names=["user_id", "reservation_id"],
        )
        errors = validate_plan_expressions(pdef, env.tool_registry, env.plan_registry)
        halted_errors = [e for e in errors if "'halted'" in e]
        assert len(halted_errors) == 1
        assert "cancel_flight" in halted_errors[0]

    def test_missing_accepted_branch_reported(self, env):
        """Invoke with only a halted branch but no accepted branch → error."""
        from soteria.utils.compile import validate_plan_expressions
        from soteria.utils.schemas import PlanDef, TransitionDef, SubPlanCallDef

        pdef = PlanDef(
            name="test",
            states=["s0", "fail"],
            initial_state="s0",
            accepting=[],
            halting=["fail"],
            variables={"user_id": "str", "reservation_id": "str"},
            transitions=[
                TransitionDef(
                    src="s0", dst="fail",
                    action="__invoke__cancel_flight",
                    args=[{"var": "user_id"}, {"var": "reservation_id"}],
                    sub_plan_call=SubPlanCallDef(
                        plan_name="cancel_flight",
                        args=[{"var": "user_id"}, {"var": "reservation_id"}],
                    ),
                    invoke_outcome="halted",
                ),
            ],
            input_names=["user_id", "reservation_id"],
        )
        errors = validate_plan_expressions(pdef, env.tool_registry, env.plan_registry)
        accepted_errors = [e for e in errors if "'accepted'" in e]
        assert len(accepted_errors) == 1
        assert "cancel_flight" in accepted_errors[0]

    def test_both_branches_present_no_error(self, env):
        """Invoke with both accepted and halted branches → no error."""
        from soteria.utils.compile import validate_plan_expressions
        from soteria.utils.schemas import PlanDef, TransitionDef, SubPlanCallDef

        pdef = PlanDef(
            name="test",
            states=["s0", "done", "fail"],
            initial_state="s0",
            accepting=["done"],
            halting=["fail"],
            variables={"user_id": "str", "reservation_id": "str"},
            transitions=[
                TransitionDef(
                    src="s0", dst="done",
                    action="__invoke__cancel_flight",
                    args=[{"var": "user_id"}, {"var": "reservation_id"}],
                    sub_plan_call=SubPlanCallDef(
                        plan_name="cancel_flight",
                        args=[{"var": "user_id"}, {"var": "reservation_id"}],
                    ),
                    invoke_outcome="accepted",
                    invoke_output_bindings=["result"],
                ),
                TransitionDef(
                    src="s0", dst="fail",
                    action="__invoke__cancel_flight",
                    args=[{"var": "user_id"}, {"var": "reservation_id"}],
                    sub_plan_call=SubPlanCallDef(
                        plan_name="cancel_flight",
                        args=[{"var": "user_id"}, {"var": "reservation_id"}],
                    ),
                    invoke_outcome="halted",
                ),
            ],
            input_names=["user_id", "reservation_id"],
        )
        errors = validate_plan_expressions(pdef, env.tool_registry, env.plan_registry)
        invoke_errors = [e for e in errors if "invoke" in e.lower() and "branch" in e.lower()]
        assert len(invoke_errors) == 0


# ===========================================================================
# DAFNY BACKEND: BUILT-IN PLAN VERIFICATION
# ===========================================================================

@pytest.mark.requires_dafny
class TestDafnyBuiltinPlans:
    """Verify built-in airline and retail plans pass with the Dafny backend.

    Each plan is verified with all domain specs.  These are integration
    tests that require the tau2-bench submodule AND Dafny installed.
    """

    @pytest.fixture(scope="class")
    def airline_env(self):
        from soteria.utils.compile import ToolRegistry, PlanRegistry, reset_solver
        from soteria.plan import Plan
        import airline_setup
        tr = ToolRegistry()
        pr = PlanRegistry()
        result = airline_setup.setup(tr, pr)
        all_specs_fn = result["specs"]["all"]
        yield tr, pr, all_specs_fn
        reset_solver()

    @pytest.fixture(scope="class")
    def retail_env(self):
        from soteria.utils.compile import ToolRegistry, PlanRegistry, reset_solver
        from soteria.plan import Plan
        import retail_setup
        tr = ToolRegistry()
        pr = PlanRegistry()
        result = retail_setup.setup(tr, pr)
        all_specs_fn = result["specs"]["all"]
        yield tr, pr, all_specs_fn
        reset_solver()

    def _verify_builtin_plan(self, name, tr, pr, specs_fn):
        from soteria.verify.verifier import verify_plan
        plan = pr._plans[name]
        specs = specs_fn()
        verify_plan(plan, specs=specs, backend="dafny",
                    tool_registry=tr, unrolling_bound=5)

    # --- Airline plans (excluding book_flight) ---

    @pytest.mark.slow
    def test_airline_cancel_flight(self, airline_env):
        self._verify_builtin_plan("cancel_flight", *airline_env)

    @pytest.mark.slow
    def test_airline_compensation(self, airline_env):
        self._verify_builtin_plan("compensation", *airline_env)

    @pytest.mark.slow
    def test_airline_update_baggages(self, airline_env):
        self._verify_builtin_plan("update_baggages", *airline_env)

    @pytest.mark.slow
    def test_airline_update_flights(self, airline_env):
        self._verify_builtin_plan("update_flights", *airline_env)

    @pytest.mark.slow
    def test_airline_update_passengers(self, airline_env):
        self._verify_builtin_plan("update_passengers", *airline_env)

    # --- Retail plans ---

    @pytest.mark.slow
    def test_retail_cancel_order(self, retail_env):
        self._verify_builtin_plan("cancel_order", *retail_env)

    @pytest.mark.slow
    def test_retail_exchange_order(self, retail_env):
        self._verify_builtin_plan("exchange_order", *retail_env)

    @pytest.mark.slow
    def test_retail_modify_order_address(self, retail_env):
        self._verify_builtin_plan("modify_order_address", *retail_env)

    @pytest.mark.slow
    def test_retail_modify_order_items(self, retail_env):
        self._verify_builtin_plan("modify_order_items", *retail_env)

    @pytest.mark.slow
    def test_retail_modify_order_payment(self, retail_env):
        self._verify_builtin_plan("modify_order_payment", *retail_env)

    @pytest.mark.slow
    def test_retail_return_order(self, retail_env):
        self._verify_builtin_plan("return_order", *retail_env)


@pytest.mark.requires_dafny
class TestDafnyPreCallContext:
    """Verify that the Dafny backend handles pre-called actions correctly.

    A plan that has book_reservation but NOT get_user_details should:
    - FAIL verification without pre_called_context (spec is skipped,
      or the ForAll/Exists can't be satisfied)
    - PASS verification with pre_called_context that provides the
      absent action's auto-lookup result
    """

    @pytest.fixture(scope="class")
    def airline_env(self):
        from soteria.utils.compile import ToolRegistry, PlanRegistry, reset_solver
        import airline_setup
        tr = ToolRegistry()
        pr = PlanRegistry()
        result = airline_setup.setup(tr, pr)
        yield tr, pr, result
        reset_solver()

    @pytest.mark.slow
    def test_booking_plan_with_pre_called_get_user(self, airline_env):
        """A simple booking plan (no get_user_details) should pass
        verification when get_user_details is replayed from the prior
        trajectory."""
        from soteria.plan import Plan
        from soteria.verify.dafny import emit_dafny
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay
        from soteria.verify.dafny.driver import run_dafny_verify
        from soteria.verify import (
            ForAll, Exists, happens_before, call,
        )

        tr, pr, result = airline_env
        plan_text = """
def main(user_id: str, reservation_id: str):
    requires(user_id != '')
    requires(reservation_id != '')
    @state
    def start():
        resv = call(get_reservation_details, reservation_id)
        goto(done)

    accepting(done)
"""
        plans = Plan.parse_from(plan_text, tr, pr)
        plan = plans["main"]
        plan.analyze()

        c_resv = call("c_resv", "get_reservation_details")
        c_user = call("c_user", "get_user_details")
        spec = ForAll(c_resv,
            body=Exists(c_user,
                body=happens_before(c_user, c_resv),
                fix="fix"),
            fix="fix")

        # Without replay: spec should be skipped
        dfy_no_replay = emit_dafny(plan, specs=[spec])
        assert "SKIP" in dfy_no_replay

        # With trajectory replay: spec should be generated and pass
        replay = TrajectoryReplay(
            steps=[ReplayStep(
                action="get_user_details",
                input_vars=(frozenset({"user_id"}),),
                arg_concrete=("usr_123",),
                result_concrete="fake_user",
                provenance={"$__result__": frozenset({"user_id"})},
            )],
            ground_values={"user_id": "usr_123", "reservation_id": "res_456"},
        )
        dfy = emit_dafny(plan, specs=[spec],
                         tool_registry=tr,
                         trajectory_replay=replay)
        assert "CallRecord_get_user_details" in dfy
        assert "r_replay_0" in dfy
        assert "get_user_details(" in dfy

        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, f"Dafny verification failed: {[e.msg for e in result.errors]}"


@pytest.mark.requires_dafny
class TestEndToEndMultiSubgoalReplay:
    """End-to-end test: multi-subgoal cancellation with trajectory replay.

    Simulates a realistic conversational flow for task 0 (cancel
    reservation EHGLP3 for user emma_kim_9957):

      Subgoal 1: get_user_details(user_id) → extract user info
      Subgoal 2: get_reservation_details + check_no_flown + cancel_reservation

    After subgoal 1, the trajectory is replayed into subgoal 2's
    verification.  The cross-subgoal HappensBefore spec
    (get_user_details before cancel_reservation) must pass via the
    replayed ghost record.

    This validates that:
    - Trajectory construction from trace events works
    - Replay method calls produce valid Dafny
    - Ghost state and provenance propagate across subgoals
    - Ground values satisfy plan requires
    - Sanity check assertions pass
    - Final spec assertions pass
    """

    @pytest.fixture(scope="class")
    def airline_env(self):
        from soteria.utils.compile import ToolRegistry, PlanRegistry, reset_solver
        import airline_setup
        tr = ToolRegistry()
        pr = PlanRegistry()
        result = airline_setup.setup(tr, pr)
        specs = result["specs"]["all"]()
        yield tr, pr, specs
        reset_solver()

    @pytest.mark.slow
    def test_cancel_flow_three_subgoals(self, airline_env):
        """Full cancellation flow across three subgoals with Dafny verify
        at each stage, verifying incremental trajectory replay.

        Subgoal 1: get_user_details
        Subgoal 2: get_reservation_details (replay: subgoal 1)
        Subgoal 3: check_no_flown + cancel_reservation (replay: subgoals 1+2)

        The hardest part is subgoal 3: the cancel spec requires both
        get_user_details AND get_reservation_details to precede
        cancel_reservation, and BOTH come from the replay — neither
        is in subgoal 3's plan.
        """
        from soteria.plan import Plan
        from soteria.verify.dafny import emit_dafny
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay
        from soteria.verify.dafny.driver import run_dafny_verify

        tr, pr, specs = airline_env

        # ==============================================================
        # SUBGOAL 1: Look up user details
        # ==============================================================
        plan1_text = """
def main(user_id: str):
    requires(user_id != '')
    @state
    def start():
        user = call(get_user_details, user_id)
        goto(done)
    accepting(done)
"""
        plans1 = Plan.parse_from(plan1_text, tr, pr)
        plan1 = plans1["main"]
        plan1.analyze()

        dfy1 = emit_dafny(plan1, specs=specs, tool_registry=tr)
        result1 = run_dafny_verify(dfy1, timeout_sec=120)
        assert result1.passed, (
            f"Subgoal 1 failed:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result1.errors)
        )

        # Simulated trace from subgoal 1
        trace_sg1 = [
            ReplayStep(
                action="get_user_details",
                arg_concrete=("emma_kim_9957",),
                input_vars=(frozenset({"user_id"}),),
                result_concrete="<User>",
                provenance={"$__result__": frozenset({"user_id"})},
            ),
        ]

        # ==============================================================
        # SUBGOAL 2: Look up reservation details
        # Replay: subgoal 1 (get_user_details)
        # ==============================================================
        plan2_text = """
def main(user_id: str, reservation_id: str):
    requires(user_id != '')
    requires(reservation_id != '')
    @state
    def start():
        reservation = call(get_reservation_details, reservation_id)
        goto(done)
    accepting(done)
"""
        plans2 = Plan.parse_from(plan2_text, tr, pr)
        plan2 = plans2["main"]
        plan2.analyze()

        replay_sg2 = TrajectoryReplay(
            steps=trace_sg1,
            ground_values={
                "user_id": "emma_kim_9957",
                "reservation_id": "EHGLP3",
            },
        )

        dfy2 = emit_dafny(plan2, specs=specs, tool_registry=tr,
                          trajectory_replay=replay_sg2)
        result2 = run_dafny_verify(dfy2, timeout_sec=120)
        assert result2.passed, (
            f"Subgoal 2 failed with replay:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result2.errors)
        )

        # Simulated trace from subgoal 2
        trace_sg2 = trace_sg1 + [
            ReplayStep(
                action="get_reservation_details",
                arg_concrete=("EHGLP3",),
                input_vars=(frozenset({"reservation_id"}),),
                result_concrete="<Reservation>",
                provenance={
                    "$__result__": frozenset({"reservation_id"}),
                },
            ),
        ]

        # ==============================================================
        # SUBGOAL 3: Check eligibility and cancel
        # Replay: subgoals 1+2 (get_user_details, get_reservation_details)
        # Both are ABSENT from this plan — the replay must provide
        # ghost records for both so the cross-subgoal HappensBefore
        # specs pass.
        # ==============================================================
        plan3_text = """
def main(user_id: str, reservation_id: str):
    requires(user_id != '')
    requires(reservation_id != '')
    @state
    def start():
        reservation = call(get_reservation_details, reservation_id)
        goto(check)
    @state
    def check():
        if len(reservation.flights) >= 1:
            no_flown = call(check_no_flown, reservation.flights)
            goto(decide)
        else:
            goto(fail)
    @state
    def decide():
        if no_flown == True:
            cr = call(cancel_reservation, reservation_id)
            goto(done)
        else:
            goto(fail)
    accepting(done)
    halting(fail)
"""
        plans3 = Plan.parse_from(plan3_text, tr, pr)
        plan3 = plans3["main"]
        plan3.analyze()

        replay_sg3 = TrajectoryReplay(
            steps=trace_sg2,
            ground_values={
                "user_id": "emma_kim_9957",
                "reservation_id": "EHGLP3",
            },
        )

        dfy3 = emit_dafny(plan3, specs=specs, tool_registry=tr,
                          trajectory_replay=replay_sg3)

        # Structural checks — both replayed actions produce ghost records
        assert "r_replay_0" in dfy3, "get_user_details replay call"
        assert "get_user_details(" in dfy3, "Replay calls get_user_details"
        # get_reservation_details from replay is in the plan too, so it
        # appears as both replay and plan transition — only replay if
        # it's a spec-relevant absent action.  The plan's own call
        # handles the ghost record for the plan path.
        assert "CallRecord_get_user_details" in dfy3
        assert 'assume user_id == "emma_kim_9957"' in dfy3
        assert 'assume reservation_id == "EHGLP3"' in dfy3

        result3 = run_dafny_verify(dfy3, timeout_sec=120)
        assert result3.passed, (
            f"Subgoal 3 failed with two-step replay:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result3.errors)
        )

        # Without replay, cross-subgoal spec should be skipped
        dfy3_no_replay = emit_dafny(plan3, specs=specs, tool_registry=tr)
        skip_lines = [
            l for l in dfy3_no_replay.split("\n")
            if "SKIP" in l and "get_user_details" in l
        ]
        assert skip_lines, (
            "Without replay, get_user_details specs should be SKIP'd"
        )


@pytest.mark.requires_dafny
class TestDafnyForeachInvariant:
    """Foreach loops calling tools with postconditions should pass
    Dafny verification.  The emitter generates a loop invariant and
    a per-iteration hint assertion that connects the axiom method's
    ensures to the invariant."""

    @pytest.fixture(scope="class")
    def airline_env(self):
        from soteria.utils.compile import ToolRegistry, PlanRegistry, reset_solver
        import airline_setup
        tr = ToolRegistry()
        pr = PlanRegistry()
        airline_setup.setup(tr, pr)
        yield tr, pr
        reset_solver()

    @pytest.mark.slow
    def test_foreach_get_reservation_details(self, airline_env):
        """A plan that fetches user details then for_each's over
        reservations calling get_reservation_details (which has
        post=$__result__.reservation_id == reservation_id) should
        pass Dafny verification."""
        from soteria.plan import Plan
        from soteria.verify.dafny import emit_dafny
        from soteria.verify.dafny.driver import run_dafny_verify

        tr, pr = airline_env
        plan_text = """
def main(user_id: str):
    requires(user_id != '')
    @state
    def lookup():
        user = call(get_user_details, user_id)
        goto(fetch)

    @state
    def fetch():
        if len(user.reservations) >= 1:
            reservations = for_each(rid, user.reservations,
                when=rid != '',
                do=get_reservation_details(rid))
            goto(done)
        else:
            goto(done)

    accepting(done)
"""
        plans = Plan.parse_from(plan_text, tr, pr)
        plan = plans["main"]
        plan.analyze()

        dfy = emit_dafny(plan, specs=None)
        # Verify the ghost witness invariant and post-loop proof are present
        assert "src_idx" in dfy
        assert "forall fj" in dfy
        assert "forall i |" in dfy

        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, (
            f"Foreach with postcondition failed Dafny verify:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result.errors)
        )


@pytest.mark.requires_dafny
class TestDafnyTransferAfterSubgoals:
    """A trivial transfer-to-human plan with a rich pre-call context
    from prior subgoals should pass Dafny verification.

    Reproduces the bug where pre-call ghost index variables (gi_*_pre)
    were emitted in hints but never declared — because no spec had an
    action overlapping with the plan's transitions.
    """

    @pytest.fixture(scope="class")
    def airline_env(self):
        from soteria.utils.compile import ToolRegistry, PlanRegistry, reset_solver
        import airline_setup
        tr = ToolRegistry()
        pr = PlanRegistry()
        result = airline_setup.setup(tr, pr)
        all_specs_fn = result["specs"]["all"]
        yield tr, pr, all_specs_fn
        reset_solver()

    @pytest.mark.slow
    def test_transfer_with_prior_subgoal_context(self, airline_env):
        """A plan that only calls transfer_to_human_agents should pass
        verification even when pre_called_context contains many prior
        actions (get_reservation_details, check_no_flown, etc.) from
        earlier subgoals."""
        from soteria.plan import Plan
        from soteria.verify.dafny import emit_dafny
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay
        from soteria.verify.dafny.driver import run_dafny_verify
        from tau2.domains.airline.data_model import (
            User, Reservation, ReservationFlight, Name, Address, Passenger,
        )

        tr, pr, all_specs_fn = airline_env
        specs = all_specs_fn()

        plan_text = """
def main(summary: str):
    requires(summary != '')
    @state
    def start():
        result = call(transfer_to_human_agents, summary)
        goto(done)

    accepting(done)
"""
        plans = Plan.parse_from(plan_text, tr, pr)
        plan = plans["main"]
        plan.analyze()

        resv_flight = ReservationFlight(
            flight_number="HAT100", origin="MCO", destination="CLT",
            date="2024-05-20", price=150,
        )
        user = User(
            user_id="usr_1",
            full_name=Name(first_name="A", last_name="B"),
            address=Address(address1="1 St", address2="", city="X",
                            country="US", state="FL", zip="00000"),
            email="a@b.com", dob="1990-01-01",
            payment_methods={}, saved_passengers=[],
            membership="regular", reservations=["res_1"],
        )
        resv = Reservation(
            reservation_id="res_1", user_id="usr_1",
            origin="MCO", destination="CLT", flight_type="one_way",
            cabin="economy", flights=[resv_flight],
            passengers=[Passenger(first_name="A", last_name="B",
                                  dob="1990-01-01")],
            payment_history=[], created_at="2024-05-14T10:00:00",
            total_baggages=0, nonfree_baggages=0, insurance="no",
            status=None,
        )

        # Simulate rich trajectory replay from prior subgoals
        replay = TrajectoryReplay(
            steps=[
                ReplayStep(action="get_user_details",
                           arg_concrete=("usr_1",),
                           input_vars=(frozenset(),),
                           result_concrete=user,
                           provenance={"$__result__": frozenset({"user_id"})}),
                ReplayStep(action="get_reservation_details",
                           arg_concrete=("res_1",),
                           input_vars=(frozenset(),),
                           result_concrete=resv,
                           provenance={"$__result__": frozenset({"reservation_id"})}),
                ReplayStep(action="check_no_flown",
                           arg_concrete=([resv_flight],),
                           input_vars=(frozenset(),),
                           result_concrete=True,
                           provenance={"$__result__": frozenset({"reservation"})}),
                ReplayStep(action="cancel_reservation",
                           arg_concrete=("res_1",),
                           input_vars=(frozenset(),),
                           result_concrete=True,
                           provenance={"$__result__": frozenset({"reservation_id"})}),
            ],
            ground_values={"summary": "cancel requested"},
        )

        dfy = emit_dafny(plan, specs=specs,
                         tool_registry=tr,
                         trajectory_replay=replay)

        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, (
            f"Transfer-to-human plan failed Dafny verify:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result.errors)
        )


@pytest.mark.requires_dafny
class TestConversationalStateLifecycle:
    """End-to-end test exercising the full SoteriaAgentState lifecycle
    across multiple subgoals with the real airline domain.

    Simulates the state transitions that happen during a conversational
    evaluation: auto-lookups → plan verification → PGAS init →
    execution context merge → next subgoal planning → replan.

    This catches API mismatches between ContextEntry and any code that
    still references the removed execution_provenance field, or treats
    execution_context values as raw Any instead of ContextEntry.
    """

    @pytest.fixture(scope="class")
    def airline_env(self):
        from soteria.utils.compile import ToolRegistry, PlanRegistry, reset_solver
        import airline_setup
        tr = ToolRegistry()
        pr = PlanRegistry()
        result = airline_setup.setup(tr, pr)
        all_specs_fn = result["specs"]["all"]
        yield tr, pr, all_specs_fn
        reset_solver()

    @pytest.mark.slow
    def test_multi_subgoal_state_no_crash(self, airline_env):
        """Simulate 3 subgoals with execution context accumulation,
        then verify a plan for the 4th subgoal.  Exercises every
        execution_context formatting code path."""
        from soteria.plan import Plan
        from soteria.verify.dafny import emit_dafny
        from soteria.verify.dafny.driver import run_dafny_verify
        from soteria.api.conversational import (
            SoteriaAgentState, ContextEntry,
            _format_provenance, _summarize_val, _make_provenance,
        )
        from soteria.system import Rule, TraceEvent

        tr, pr, all_specs_fn = airline_env
        specs = all_specs_fn()

        from tau2.domains.airline.data_model import (
            User, Reservation, ReservationFlight, Name, Address, Passenger,
        )

        resv_flight = ReservationFlight(
            flight_number="HAT100", origin="MCO", destination="CLT",
            date="2024-05-20", price=150,
        )
        user_obj = User(
            user_id="amelia_sanchez_4739",
            full_name=Name(first_name="Amelia", last_name="Sanchez"),
            address=Address(address1="1 St", address2="", city="Miami",
                            country="USA", state="FL", zip="33101"),
            email="a@test.com", dob="1990-01-01",
            payment_methods={}, saved_passengers=[],
            membership="regular", reservations=["3FRNFB"],
        )
        resv_obj = Reservation(
            reservation_id="3FRNFB", user_id="amelia_sanchez_4739",
            origin="MCO", destination="CLT", flight_type="one_way",
            cabin="economy", flights=[resv_flight],
            passengers=[Passenger(first_name="Amelia", last_name="Sanchez",
                                  dob="1990-01-01")],
            payment_history=[], created_at="2024-05-14T10:00:00",
            total_baggages=0, nonfree_baggages=0, insurance="no",
            status=None,
        )

        # --- Build state as if 3 subgoals have executed ---
        state = SoteriaAgentState()

        # Subgoal 1: auto-lookup get_user_details
        lookup_prov = {"$get_user_details_result": frozenset({"user_id"})}
        state.accumulated_trace.append(TraceEvent(
            rule=Rule.CALL, src_label="$lookup", dst_label="$lookup",
            action="get_user_details",
            args=("amelia_sanchez_4739",),
            result=user_obj,
            provenance=lookup_prov,
        ))
        state.provenance_graph.add_event(lookup_prov)
        state.execution_context["$get_user_details_result"] = ContextEntry(
            value={"user_id": "amelia_sanchez_4739", "reservations": ["3FRNFB"]},
            tag="auto_lookup",
            provenance=frozenset({"user_id"}),
            action="get_user_details",
        )
        state.execution_context["user_id"] = ContextEntry(
            value="amelia_sanchez_4739", tag="execution",
            provenance=frozenset(),
        )

        # Subgoal 2: plan executed get_reservation_details + check_no_flown
        resv_prov = {"$get_reservation_details_result": frozenset({"reservation_id"}),
                     "reservation": frozenset({"reservation_id"})}
        state.accumulated_trace.append(TraceEvent(
            rule=Rule.CALL, src_label="lookup", dst_label="check",
            action="get_reservation_details",
            args=("3FRNFB",),
            result=resv_obj,
            provenance=resv_prov,
        ))
        state.provenance_graph.add_event(resv_prov)
        state.execution_context["reservation"] = ContextEntry(
            value={"reservation_id": "3FRNFB", "origin": "MCO"},
            tag="execution",
            provenance=frozenset({"reservation_id"}),
            action="get_reservation_details",
        )

        check_prov = {"no_flown": frozenset({"reservation"})}
        state.accumulated_trace.append(TraceEvent(
            rule=Rule.CALL, src_label="check", dst_label="decide",
            action="check_no_flown",
            args=([resv_flight],),
            result=True,
            provenance=check_prov,
        ))
        state.provenance_graph.add_event(check_prov)
        state.execution_context["no_flown"] = ContextEntry(
            value=True, tag="execution",
            provenance=frozenset({"reservation"}),
            action="check_no_flown",
        )

        # Subgoal 3: cancel_reservation executed
        cancel_prov = {"cancel_result": frozenset({"reservation_id"})}
        state.accumulated_trace.append(TraceEvent(
            rule=Rule.CALL, src_label="do_cancel", dst_label="done",
            action="cancel_reservation",
            args=("3FRNFB",),
            result=True,
            provenance=cancel_prov,
        ))
        state.provenance_graph.add_event(cancel_prov)
        state.execution_context["cancel_result"] = ContextEntry(
            value=True, tag="execution",
            provenance=frozenset({"reservation_id"}),
            action="cancel_reservation",
        )

        # --- Exercise ALL formatting code paths ---
        # This is the pattern used in _plan_and_prepare, _attempt_replan,
        # _try_fallback, and _handle_conditional_subgoal.
        ctx_lines = []
        for k, entry in state.execution_context.items():
            prov_str = _format_provenance(entry, key=k)
            if prov_str:
                ctx_lines.append(f"- {k} ({prov_str}): {_summarize_val(entry.value)}")
            else:
                ctx_lines.append(f"- {k}: {_summarize_val(entry.value)}")
        planning_context = "\n".join(ctx_lines)

        # All entries should format without crash
        assert len(ctx_lines) == 5  # user_id, $get_user_details_result, reservation, no_flown, cancel_result
        assert "get_user_details" in planning_context
        assert "get_reservation_details" in planning_context
        assert "check_no_flown" in planning_context

        # --- Verify SoteriaAgentState has no stale attributes ---
        assert not hasattr(state, "execution_provenance"), \
            "execution_provenance was removed — provenance is on ContextEntry"

        # --- Build pre_called context from trace (same logic as _plan_and_prepare) ---
        pre_called: dict[str, ContextEntry] = {}
        for event in state.accumulated_trace:
            if event.rule != Rule.CALL or not event.action:
                continue
            if event.action.startswith("$") or event.action == "noop":
                continue
            result_key = f"${event.action}_result"
            tag = "auto_lookup" if event.src_label == "$lookup" else "execution"
            input_deps: frozenset[str] = frozenset()
            if event.provenance:
                input_deps = frozenset().union(*event.provenance.values())
            pre_called[result_key] = ContextEntry(
                value=event.result, tag=tag,
                provenance=input_deps, action=event.action,
            )
        assert "$get_user_details_result" in pre_called
        assert "$cancel_reservation_result" in pre_called
        assert pre_called["$get_user_details_result"].tag == "auto_lookup"
        assert pre_called["$cancel_reservation_result"].tag == "execution"

        # --- Build TrajectoryReplay from accumulated trace ---
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay
        replay_steps: list[ReplayStep] = []
        for event in state.accumulated_trace:
            if event.rule != Rule.CALL or not event.action:
                continue
            if event.action.startswith("$") or event.action == "noop":
                continue
            concrete = tuple(event.args) if event.args else ()
            iv = event.input_vars
            if iv is None:
                iv = tuple(frozenset() for _ in concrete)
            replay_steps.append(ReplayStep(
                action=event.action,
                arg_concrete=concrete,
                input_vars=iv,
                result_concrete=event.result,
                provenance=event.provenance or {},
            ))

        # --- Verify a trivial transfer plan with this full context ---
        plan_text = """
def main(summary: str):
    requires(summary != '')
    @state
    def start():
        result = call(transfer_to_human_agents, summary)
        goto(done)
    accepting(done)
"""
        plans = Plan.parse_from(plan_text, tr, pr)
        plan = plans["main"]
        plan.analyze()

        replay = TrajectoryReplay(
            steps=replay_steps,
            ground_values={"summary": "cancel requested"},
        )
        dfy = emit_dafny(plan, specs=specs,
                         tool_registry=tr,
                         trajectory_replay=replay)
        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, (
            f"Plan with rich prior context failed:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result.errors)
        )

        # --- Also verify a cancel plan with specs ---
        cancel_text = """
def main(user_id: str, reservation_id: str):
    requires(user_id != '')
    requires(reservation_id != '')
    @state
    def start():
        resv = call(get_reservation_details, reservation_id)
        goto(check)
    @state
    def check():
        if len(resv.flights) >= 1:
            ok = call(check_no_flown, resv.flights)
            goto(decide)
        else:
            goto(fail)
    @state
    def decide():
        if ok == True:
            cr = call(cancel_reservation, reservation_id)
            goto(done)
        else:
            goto(fail)
    accepting(done)
    halting(fail)
"""
        plans2 = Plan.parse_from(cancel_text, tr, pr)
        plan2 = plans2["main"]
        plan2.analyze()

        replay2 = TrajectoryReplay(
            steps=replay_steps,
            ground_values={"user_id": "usr_123", "reservation_id": "res_456"},
        )
        dfy2 = emit_dafny(plan2, specs=specs,
                          tool_registry=tr,
                          trajectory_replay=replay2)
        result2 = run_dafny_verify(dfy2, timeout_sec=120)
        assert result2.passed, (
            f"Cancel plan with trajectory replay failed:\n"
            + "\n".join(f"  {e.spec}: {e.msg}" for e in result2.errors)
        )


@pytest.mark.requires_dafny
class TestDafnyStringComparison:
    """String comparison guards (>=, <) must emit lexicographic helpers
    (StringLe/StringLt), not raw Z3 ``str.<=``/``str.<`` or Dafny's
    built-in ``<=``/``<`` (which is prefix on ``seq<char>``)."""

    @pytest.fixture(scope="class")
    def retail_env(self):
        from soteria.utils.compile import ToolRegistry, PlanRegistry, reset_solver
        import retail_setup
        tr = ToolRegistry()
        pr = PlanRegistry()
        retail_setup.setup(tr, pr)
        yield tr, pr
        reset_solver()

    @pytest.mark.slow
    def test_string_comparison_guards(self, retail_env):
        """Plan with string >= / < guards should emit StringLe/StringLt
        calls and pass Dafny verification via the totality lemma."""
        from soteria.plan import Plan
        from soteria.verify.dafny import emit_dafny
        from soteria.verify.dafny.driver import run_dafny_verify

        tr, pr = retail_env
        plan_text = """
def main(date_a: str, date_b: str):
    requires(date_a != '')
    requires(date_b != '')

    @state
    def compare():
        if date_a >= date_b:
            result_id = 'a'
            goto(done)
        else:
            result_id = 'b'
            goto(done)

    accepting(done)
"""
        plans = Plan.parse_from(plan_text, tr, pr)
        plan = plans["main"]
        plan.analyze()

        dfy = emit_dafny(plan, specs=None, tool_registry=tr)
        assert "str.<(" not in dfy, "Raw Z3 str.< leaked into Dafny output"
        assert "str.<=(" not in dfy, "Raw Z3 str.<= leaked into Dafny output"
        assert "StringLe(" in dfy, "Expected StringLe helper call"
        assert "StringLt(" in dfy, "Expected StringLt helper call"
        assert "StringOrder_Total(" in dfy, "Expected totality lemma call"

        result = run_dafny_verify(dfy, timeout_sec=120)
        assert result.passed, (
            f"String comparison plan failed Dafny verify:\n"
            + "\n".join(f"  {e.msg}" for e in result.errors)
        )
