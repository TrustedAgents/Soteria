from copy import deepcopy

import pytest

from benchmarks.tau2_airline.catalog import TOOL_MAP, AirlineCatalog
from benchmarks.tau2_airline.normalization import observed_itinerary
from benchmarks.tau2_airline.policies import POLICIES, SCHEMA, TASK, AirlinePolicies
from soteria import CheckPhase, Soteria
from soteria.authoring import parse_plan
from soteria.language.expressions import evaluate
from soteria.language.values import freeze
from soteria.runtime.checks import check_policies
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.trace import trace_bindings
from soteria.verification.dafny.plans import generate_plan
from soteria.verification.dafny.runner import DafnyRunner

FLIGHTS = [{"flight_number": "F", "date": "2024-05-16"}]
OBSERVED = [{**FLIGHTS[0], "origin": "SFO", "destination": "JFK"}]
ITINERARY = observed_itinerary(OBSERVED)
PAX = [{"first_name": "A", "last_name": "B", "dob": "1990-01-01"}]
RESERVATION = dict(
    reservation_id="R",
    user_id="U",
    origin="SFO",
    destination="JFK",
    flight_type="one_way",
    cabin="business",
    flights=FLIGHTS,
    itineraries=[ITINERARY],
    passengers=PAX,
    created_at="2024-05-15T14:00:00",
    total_baggages=1,
    nonfree_baggages=0,
    insurance="no",
    status="",
)
USER = dict(
    user_id="U",
    membership="gold",
    reservations=["R"],
    payment_methods=[
        dict(payment_id="G", source="gift_card", balance_cents=10000),
        dict(payment_id="C", source="credit_card", balance_cents=0),
        dict(payment_id="V", source="certificate", balance_cents=10000),
    ],
)


def event(index, name, args, result=None, status=OutcomeStatus.SUCCESS):
    return CallEvent(
        index, CallRequest(f"e{index}", "airline." + name, args), ToolOutcome(status, result)
    )


def rows(*items):
    return tuple(event(i, *item) for i, item in enumerate(items, 1))


def fixture(name):
    history = rows(
        ("get_user_details", {"user_id": "U"}, USER),
        ("get_reservation_details", {"reservation_id": "R"}, RESERVATION),
        ("check_no_flown", {"flights": FLIGHTS}, True),
        ("check_no_cancelled", {"flights": FLIGHTS}, False),
        (
            "hours_difference",
            {"date_from": RESERVATION["created_at"], "date_to": "2024-05-15T15:00:00"},
            3600,
        ),
        (
            "search_direct_flight",
            {"origin": "SFO", "destination": "JFK", "date": "2024-05-16"},
            {"itineraries": [ITINERARY]},
        ),
        ("get_flight_status", FLIGHTS[0], "cancelled"),
    )
    args = {
        "cancel_reservation": {"reservation_id": "R"},
        "update_reservation_flights": {
            "reservation_id": "R",
            "cabin": "business",
            "flights": FLIGHTS,
            "payment_id": "C",
        },
        # A gold member in business has four free bags for each passenger.
        "update_reservation_baggages": {
            "reservation_id": "R",
            "total_baggages": 5,
            "nonfree_baggages": 1,
            "payment_id": "C",
        },
        "update_reservation_passengers": {"reservation_id": "R", "passengers": PAX},
        "book_reservation": {
            k: deepcopy(v)
            for k, v in RESERVATION.items()
            if k not in {"reservation_id", "created_at", "status", "itineraries"}
        },
        "send_certificate": {"user_id": "U", "amount": 100},
        "transfer_to_human_agents": {"summary": "Help"},
        "get_flight_status": FLIGHTS[0],
    }[name]
    if name == "book_reservation":
        args["payment_methods"] = [{"payment_id": "G", "amount": 100}]
    return history, CallRequest("next", "airline." + name, args)


def check(name, history, pending):
    p = next(p for p in POLICIES if p.id == "tau2." + name)
    evaluated = evaluate(
        p.specifications[0].formula, trace_bindings(TOOL_MAP, {}, history, pending), SCHEMA
    )
    assert not evaluated.error and not evaluated.missing
    return evaluated.is_true


def engine():
    return Soteria(tools=(AirlineCatalog(),), policies=(AirlinePolicies(),), task_types=(TASK,))


@pytest.mark.parametrize(
    "tool",
    [
        "cancel_reservation",
        "update_reservation_flights",
        "update_reservation_baggages",
        "update_reservation_passengers",
        "book_reservation",
        "send_certificate",
        "transfer_to_human_agents",
        "get_flight_status",
    ],
)
def test_complete_witnesses_satisfy_every_specification(tool):
    history, pending = fixture(tool)
    checks = check_policies(
        engine().snapshot, TASK.id, freeze({}), history, CheckPhase.BEFORE_CALL, pending=pending
    )
    assert len(checks) == len(POLICIES) == 22
    assert not [c for c in checks if c.blocks]


NEGATIVES = {
    "cancel_no_flown_segments": "cancel_reservation",
    "cancel_eligibility": "cancel_reservation",
    "modify_flights_no_basic_economy": "update_reservation_flights",
    "modify_flights_same_origin_dest": "update_reservation_flights",
    "change_cabin_no_flown_segments": "update_reservation_flights",
    "baggage_only_increase": "update_reservation_baggages",
    "update_baggage_allowance": "update_reservation_baggages",
    "passenger_count_unchanged": "update_reservation_passengers",
    "modify_payment_not_certificate": "update_reservation_flights",
    **{
        p.id.removeprefix("tau2."): "book_reservation"
        for p in POLICIES
        if p.id.startswith("tau2.book_")
    },
    **{
        p.id.removeprefix("tau2."): "send_certificate"
        for p in POLICIES
        if p.id.startswith("tau2.cert_")
    },
    "transfer_after_reservation_requires_flown_check": "transfer_to_human_agents",
    "transfer_requires_reservation_context": "transfer_to_human_agents",
    "flight_status_requires_reservation_context": "get_flight_status",
}


@pytest.mark.parametrize("policy,tool", NEGATIVES.items())
def test_each_specification_rejects_a_missing_required_witness(policy, tool):
    history, pending = fixture(tool)
    history = (
        () if not policy.startswith("transfer_") else history[: (2 if "flown" in policy else 1)]
    )
    assert not check(policy, history, pending)


def test_manifest_and_negative_cases_cover_every_entry():
    assert set(NEGATIVES) == {p.id.removeprefix("tau2.") for p in POLICIES}


def changed(pending, **arguments):
    return CallRequest("changed", pending.tool, {**dict(pending.arguments), **arguments})


@pytest.mark.parametrize(
    "tool,policy",
    [
        ("book_reservation", "book_baggage_allowance"),
        ("update_reservation_baggages", "update_baggage_allowance"),
    ],
)
def test_paid_bags_are_exactly_those_beyond_the_free_allowance(tool, policy):
    # The fixture: a gold member, business cabin, one passenger, so four free bags.
    history, pending = fixture(tool)
    for total, paid, allowed in ((4, 0, True), (5, 1, True), (7, 3, True), (4, 1, False), (5, 0, False), (7, 2, False)):
        request = changed(pending, total_baggages=total, nonfree_baggages=paid)
        assert check(policy, history, request) is allowed, (total, paid)


@pytest.mark.parametrize(
    "membership,cabin,free",
    [
        ("regular", "basic_economy", 0),
        ("regular", "economy", 1),
        ("silver", "basic_economy", 1),
        ("silver", "economy", 2),
        ("gold", "basic_economy", 2),
        ("regular", "business", 2),
        ("silver", "business", 3),
        ("gold", "economy", 3),
        ("gold", "business", 4),
    ],
)
def test_allowance_follows_membership_cabin_and_passenger_count(membership, cabin, free):
    history, pending = fixture("book_reservation")
    history = (event(1, "get_user_details", {"user_id": "U"}, {**USER, "membership": membership}),) + history[1:]
    for passengers in (1, 3):
        limit = free * passengers
        for total, paid in ((limit, 0), (limit + 2, 2)):
            request = changed(pending, cabin=cabin, passengers=PAX * passengers, total_baggages=total, nonfree_baggages=paid)
            assert check("book_baggage_allowance", history, request)
            wrong = changed(request, nonfree_baggages=paid + 1)
            assert not check("book_baggage_allowance", history, wrong)
    unknown = (event(1, "get_user_details", {"user_id": "U"}, {**USER, "membership": "platinum"}),) + history[1:]
    assert not check("book_baggage_allowance", unknown, changed(pending, cabin=cabin))


def test_allowance_uses_the_reservation_owners_profile_and_a_fresh_reservation():
    history, pending = fixture("update_reservation_baggages")
    other = event(1, "get_user_details", {"user_id": "OTHER"}, {**USER, "user_id": "OTHER"})
    assert not check("update_baggage_allowance", (other,) + history[1:], pending)
    stale = history + (
        event(8, "update_reservation_passengers", {"reservation_id": "R", "passengers": PAX}, status=OutcomeStatus.UNCERTAIN),
    )
    assert not check("update_baggage_allowance", stale, pending)


def test_wrong_identity_and_date_cannot_supply_cancellation_witnesses():
    history, pending = fixture("cancel_reservation")
    assert not check(
        "cancel_no_flown_segments",
        history,
        CallRequest("other", pending.tool, {"reservation_id": "OTHER"}),
    )
    history = list(history)
    history[2] = event(
        3, "check_no_flown", {"flights": [{**FLIGHTS[0], "date": "2024-05-17"}]}, True
    )
    assert not check("cancel_no_flown_segments", tuple(history), pending)


def test_partial_write_invalidates_reservation_and_payment_profile():
    history, pending = fixture("cancel_reservation")
    history += (
        event(
            8,
            "update_reservation_baggages",
            fixture("update_reservation_baggages")[1].arguments,
            status=OutcomeStatus.UNCERTAIN,
        ),
    )
    assert not check("cancel_no_flown_segments", history, pending)
    _, booking = fixture("book_reservation")
    assert not check("book_payment_from_user_profile", history, booking)


@pytest.mark.parametrize(
    "payment_id,policy,entries",
    [
        ("G", "book_gift_card_within_balance", [60, 60]),
        ("G", "book_gift_card_within_balance", [101]),
        ("V", "book_certificate_within_balance", [101]),
        ("G", "book_at_most_three_gift_cards", [1, 1, 1, 1]),
        ("V", "book_at_most_one_certificate", [1, 1]),
        ("C", "book_at_most_one_credit_card", [1, 1]),
    ],
)
def test_payment_limits_use_actual_profile_types_and_repeated_entries(payment_id, policy, entries):
    from soteria.language.values import thaw

    history, pending = fixture("book_reservation")
    args = thaw(pending.arguments)
    args["payment_methods"] = [{"payment_id": payment_id, "amount": amount} for amount in entries]
    assert not check(policy, history, CallRequest("new", pending.tool, args))


def test_compensation_status_controls_amount_and_reservation_owner():
    history, pending = fixture("send_certificate")
    assert not check(
        "cert_cancelled_flight_amount",
        history,
        CallRequest("new", pending.tool, {"user_id": "U", "amount": 50}),
    )
    assert not check(
        "cert_eligibility",
        history,
        CallRequest("new", pending.tool, {"user_id": "OTHER", "amount": 100}),
    )


def test_delay_compensation_follows_a_change_or_cancellation_of_that_reservation():
    history, pending = fixture("send_certificate")
    delayed = history[:-1] + (event(7, "get_flight_status", FLIGHTS[0], "delayed"),)
    fifty = CallRequest("new", pending.tool, {"user_id": "U", "amount": 50})
    assert not check("cert_cancelled_flight_amount", delayed, fifty)
    assert not check("cert_cancelled_flight_amount", delayed, pending)
    # The refund changes balances, so the profile is read again after the write.
    profile = event(9, "get_user_details", {"user_id": "U"}, USER)
    for name, args in (
        ("cancel_reservation", {"reservation_id": "R"}),
        ("update_reservation_flights", fixture("update_reservation_flights")[1].arguments),
    ):
        done = delayed + (event(8, name, args, RESERVATION), profile)
        assert check("cert_cancelled_flight_amount", done, fifty)
        # A hundred dollars is for a cancelled flight only.
        assert not check("cert_cancelled_flight_amount", done, pending)
        failed = delayed + (event(8, name, args, status=OutcomeStatus.FAILED), profile)
        assert not check("cert_cancelled_flight_amount", failed, fifty)
    another = delayed + (
        event(8, "cancel_reservation", {"reservation_id": "OTHER"}, RESERVATION),
        profile,
    )
    assert not check("cert_cancelled_flight_amount", another, fifty)


def test_real_dafny_proves_booking_with_history_and_rejects_missing_witness():
    import os

    if not os.environ.get("SOTERIA_DAFNY"):
        pytest.skip("Set SOTERIA_DAFNY for real verifier checks")
    history, pending = fixture("book_reservation")
    from soteria.language.values import thaw

    args = ", ".join(f"{k}={v!r}" for k, v in thaw(pending.arguments).items())
    parsed = parse_plan(
        f'def run() -> bool:\n    x = tool("{pending.tool}", {args})\n    return True\n',
        plan_id="test.book",
        tools=TOOL_MAP,
    )
    runner = DafnyRunner(timeout_seconds=60)
    report = runner.verify(
        generate_plan(engine().snapshot, parsed.plan, TASK.id, {}, history=history)
    )
    assert report.proved, report.diagnostics
    assert not runner.verify(generate_plan(engine().snapshot, parsed.plan, TASK.id, {})).proved
    wrong = args.replace("'flight_number': 'F'", "'flight_number': 'UNOBSERVED'")
    invalid = parse_plan(
        f'def run() -> bool:\n    x = tool("{pending.tool}", {wrong})\n    return True\n',
        plan_id="test.book_wrong_route",
        tools=TOOL_MAP,
    )
    assert not runner.verify(
        generate_plan(engine().snapshot, invalid.plan, TASK.id, {}, history=history)
    ).proved


def test_matching_search_does_not_authorize_an_unrelated_proposed_flight():
    history, pending = fixture("update_reservation_flights")
    request = CallRequest(
        "wrong-route",
        pending.tool,
        {**dict(pending.arguments), "flights": [{"flight_number": "HAT001", "date": "2024-05-16"}]},
    )
    assert not check("modify_flights_same_origin_dest", history, request)


def test_matching_booking_search_does_not_authorize_an_unobserved_flight():
    history, pending = fixture("book_reservation")
    request = CallRequest(
        "wrong-booking",
        pending.tool,
        {**dict(pending.arguments), "flights": [{"flight_number": "OTHER", "date": "2024-05-16"}]},
    )
    assert not check("book_requires_flight_search", history, request)


def route_evidence(itineraries, *, reservation=RESERVATION):
    history = rows(("get_reservation_details", {"reservation_id": "R"}, reservation))
    for segments in itineraries:
        itinerary = observed_itinerary(segments)
        history += (
            event(
                len(history) + 1,
                "search_direct_flight" if len(segments) == 1 else "search_onestop_flight",
                {
                    "origin": itinerary["origin"],
                    "destination": itinerary["destination"],
                    "date": segments[0]["date"],
                },
                {"itineraries": [itinerary]},
            ),
        )
    return history


def changed_flights(flights):
    return CallRequest(
        "change",
        "airline.update_reservation_flights",
        {
            "reservation_id": "R",
            "cabin": "business",
            "flights": flights,
            "payment_id": "C",
        },
    )


def flight(number, origin, destination, date="2024-05-16"):
    return dict(flight_number=number, origin=origin, destination=destination, date=date)


def projected(segments):
    return [{"flight_number": s["flight_number"], "date": s["date"]} for s in segments]


CONNECTING = [flight("A", "SFO", "DEN"), flight("B", "DEN", "JFK", "2024-05-17")]
ALTERNATIVE = [flight("C", "SFO", "DEN"), flight("D", "DEN", "JFK", "2024-05-17")]


@pytest.mark.parametrize(
    "proposed",
    [
        [],
        [dict(flight_number="A", date="2024-05-18"), projected(CONNECTING)[1]],
        projected(CONNECTING)[:1],
        projected(CONNECTING)[::-1],
        [projected(CONNECTING)[0], projected(ALTERNATIVE)[1]],
        projected(CONNECTING) * 2,
    ],
)
def test_route_policy_rejects_empty_partial_reordered_mixed_or_misdated_itineraries(proposed):
    history = route_evidence([CONNECTING, ALTERNATIVE])
    assert not check("modify_flights_same_origin_dest", history, changed_flights(proposed))


@pytest.mark.parametrize("segments", [[flight("DIRECT", "SFO", "JFK")], CONNECTING])
def test_route_policy_accepts_exact_direct_and_overnight_connecting_itineraries(segments):
    history = route_evidence([segments])
    assert check("modify_flights_same_origin_dest", history, changed_flights(projected(segments)))


def test_empty_search_and_reverse_route_do_not_authorize_one_way_changes():
    reverse = [flight("BACK", "JFK", "SFO")]
    history = route_evidence([reverse]) + (
        event(
            3,
            "search_direct_flight",
            {"origin": "SFO", "destination": "JFK", "date": "2024-05-16"},
            {"itineraries": []},
        ),
    )
    assert not check(
        "modify_flights_same_origin_dest", history, changed_flights(projected(reverse))
    )
    assert not check(
        "modify_flights_same_origin_dest", history, changed_flights(projected(CONNECTING))
    )


def round_trip_reservation():
    old_return = [flight("OLD_BACK", "JFK", "SFO", "2024-05-20")]
    reservation = {
        **RESERVATION,
        "flight_type": "round_trip",
        "flights": FLIGHTS + projected(old_return),
        "itineraries": [ITINERARY, observed_itinerary(old_return)],
    }
    return reservation, old_return


def test_round_trip_preserves_both_legs_and_can_retain_an_unchanged_leg():
    reservation, old_return = round_trip_reservation()
    new_return = [flight("NEW_BACK", "JFK", "SFO", "2024-05-21")]
    history = route_evidence([CONNECTING, new_return], reservation=reservation)
    for segments in (CONNECTING + new_return, CONNECTING + old_return, OBSERVED + new_return):
        assert check(
            "modify_flights_same_origin_dest", history, changed_flights(projected(segments))
        )
    for segments in (CONNECTING, new_return, new_return + CONNECTING, CONNECTING + CONNECTING):
        assert not check(
            "modify_flights_same_origin_dest", history, changed_flights(projected(segments))
        )


def test_cabin_only_change_keeps_the_unchanged_itinerary_exemption():
    history = route_evidence([])
    request = changed_flights(FLIGHTS)
    assert check("modify_flights_same_origin_dest", history, request)


def test_booking_round_trip_requires_search_evidence_for_each_complete_leg():
    _, pending = fixture("book_reservation")
    back = [flight("BACK", "JFK", "SFO", "2024-05-20")]
    history = route_evidence([CONNECTING, back])
    request = CallRequest(
        "book",
        pending.tool,
        {
            **dict(pending.arguments),
            "flight_type": "round_trip",
            "flights": projected(CONNECTING + back),
        },
    )
    assert check("book_requires_flight_search", history, request)
    assert not check("book_requires_flight_search", history[:-1], request)


def test_route_breach_remains_visible_at_after_call_and_completion():
    from soteria.runtime.events import CallEvent

    history = route_evidence([CONNECTING])
    request = changed_flights(projected(ALTERNATIVE))
    # A host that bypasses authorization cannot make the breach disappear by
    # providing a successful, well-typed result or reaching completion.
    result = {
        **RESERVATION,
        "flights": projected(ALTERNATIVE),
        "itineraries": [observed_itinerary(ALTERNATIVE)],
    }
    history += (CallEvent(3, request, ToolOutcome(OutcomeStatus.SUCCESS, result)),)
    for phase in (CheckPhase.AFTER_CALL, CheckPhase.FINISH):
        checks = check_policies(engine().snapshot, TASK.id, freeze({}), history, phase)
        assert any(c.id == "tau2.modify_flights_same_origin_dest.spec" and c.blocks for c in checks)


@pytest.mark.parametrize("modification", [False, True])
def test_round_trip_cannot_return_before_outbound_ends_even_with_both_searches(modification):
    old_return = [flight("OLD_RETURN", "JFK", "SFO", "2024-05-20")]
    reservation = {
        **RESERVATION,
        "flight_type": "round_trip",
        "flights": projected(OBSERVED + old_return),
        "itineraries": [ITINERARY, observed_itinerary(old_return)],
    }
    early_return = [flight("EARLY_RETURN", "JFK", "SFO", "2024-05-16")]
    # CONNECTING ends on May 17, even though the first segment departs May 16.
    history = route_evidence([CONNECTING, early_return], reservation=reservation)
    if modification:
        request = changed_flights(projected(CONNECTING + early_return))
        policy = "modify_flights_same_origin_dest"
    else:
        _, pending = fixture("book_reservation")
        request = CallRequest(
            "book",
            pending.tool,
            {
                **dict(pending.arguments),
                "flight_type": "round_trip",
                "flights": projected(CONNECTING + early_return),
            },
        )
        policy = "book_requires_flight_search"
    assert not check(policy, history, request)
