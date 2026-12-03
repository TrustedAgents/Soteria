"""Each procedure plan, verified by real Dafny and executed on the native airline tools."""

import os
from pathlib import Path

import pytest

pytest.importorskip("tau2")
from tau2.data_model.message import ToolCall
from tau2.utils import DATA_DIR

from benchmarks.tau2_airline.bridge import Bridge, shared_engine
from benchmarks.tau2_airline.native import environment
from benchmarks.tau2_airline.normalization import decode_response
from benchmarks.tau2_airline.plans import OBSERVATIONS, PROCEDURES, PROFILE_LIMIT, AirlinePlans
from benchmarks.tau2_airline.policies import TASK
from soteria.language.values import thaw

pytestmark = pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")

USER = "mei_hernandez_8984"
CARD, GIFT, CERTIFICATE = "credit_card_6082923", "gift_card_5309492", "certificate_7502997"


class Desk:
    """A bridge wired to the native tools, without a model."""

    def __init__(self):
        data = Path(DATA_DIR) / "tau2" / "domains" / "airline"
        if not (data / "db.json").exists():
            pytest.skip("Original tau2 airline data unavailable")
        self.env = environment(data)
        self.db = self.env.tools.db
        # One engine for the whole file, as in a run: a procedure's certificate
        # is proved once and every later test is admitted from it.
        self.bridge = Bridge(shared_engine(), lambda kind, value: None)

    def run(self, plan_id, **bindings):
        """Verify and install the plan, then execute while one step is enabled."""
        proof = self.bridge.propose(plan_id="airline." + plan_id, bindings=bindings)
        if not proof["proved"]:
            return proof
        while True:
            view = self.bridge.view()
            if len(view["actions"]) != 1:
                return view
            request = self.bridge.dispatch(view["actions"][0]["id"])
            name = request.tool.removeprefix("airline.")
            reply = self.env.get_response(
                ToolCall(id=request.id, name=name, arguments=thaw(request.arguments))
            )
            self.bridge.observe(
                request.id, decode_response(name, reply.content, error=reply.error), error=reply.error
            )

    @property
    def calls(self):
        return [
            (e.request.tool.removeprefix("airline."), e.outcome.status.value)
            for e in self.bridge.session.history
        ]


def reservation(desk, predicate):
    return next(r for r in desk.db.reservations.values() if predicate(r))


def test_library_registers_its_procedures_and_observations():
    assert [p.id for p in PROCEDURES] == [
        "airline.cancel",
        "airline.update_baggages",
        "airline.update_passengers",
        "airline.change_cabin",
        "airline.change_oneway_flights",
        "airline.change_roundtrip_flights",
        "airline.book_oneway",
        "airline.book_roundtrip",
        "airline.compensate",
        "airline.compensate_delay",
        "airline.cancel_delayed",
    ]
    assert [p.id for p in OBSERVATIONS] == [
        "airline.inspect_reservation",
        "airline.search_route",
        "airline.read_reservation",
        "airline.user_reservations",
        "airline.airports",
    ]


def test_every_procedure_but_the_history_dependent_one_is_certified_for_all_inputs():
    certified = shared_engine().prepare(TASK.id)
    assert set(certified) == {plan.id for plan in AirlinePlans.plans}
    # The delay certificate follows a change or cancellation recorded earlier in
    # the session, which a proof from an empty trace cannot show.
    assert {name for name, proved in certified.items() if not proved} == {
        "airline.compensate_delay"
    }


def test_profile_plan_reads_every_reservation_of_the_user():
    desk = Desk()
    owned = list(desk.db.users[USER].reservations)
    assert 1 < len(owned) <= PROFILE_LIMIT
    view = desk.run("user_reservations", user_id=USER)
    assert view["finish_allowed"], view
    assert [name for name, _ in desk.calls] == ["get_user_details"] + [
        "get_reservation_details"
    ] * len(owned)
    read = [
        thaw(event.request.arguments)["reservation_id"]
        for event in list(desk.bridge.session.history)[1:]
    ]
    assert read == owned
    # A profile with no reservation is read, and nothing else.
    empty = next(u for u in desk.db.users.values() if not u.reservations)
    other = Desk()
    view = other.run("user_reservations", user_id=empty.user_id)
    assert view["finish_allowed"] and other.calls == [("get_user_details", "success")]


def test_cancel_procedure_cancels_a_business_reservation():
    desk = Desk()
    target = reservation(
        desk,
        lambda r: r.cabin == "business"
        and r.status is None
        and all(f.date > "2024-05-15" for f in r.flights),
    )
    view = desk.run("cancel", reservation_id=target.reservation_id, covered_reason=False)
    assert view["finish_allowed"], view.get("failures", view["checks"])
    assert desk.calls[-1] == ("cancel_reservation", "success")
    assert desk.db.reservations[target.reservation_id].status == "cancelled"


def upcoming(r):
    return r.status is None and all(f.date > "2024-05-16" for f in r.flights)


def unproved(outcome, specification):
    assert outcome.get("proved") is False, outcome
    return any(f.get("subject") == specification for f in outcome["failures"])


def halted(desk, view, write):
    assert view["halted"] and not view["finish_allowed"]
    assert all(name != write for name, _ in desk.calls)
    return True


def test_cancel_procedure_needs_a_covered_reason_to_rely_on_insurance():
    desk = Desk()
    target = reservation(
        desk,
        lambda r: upcoming(r)
        and r.cabin == "economy"
        and r.insurance == "yes"
        and r.created_at < "2024-05-14"
        and desk.env.tools.check_no_cancelled([f.model_dump() for f in r.flights]),
    )
    before = desk.db.get_hash()
    view = desk.run("cancel", reservation_id=target.reservation_id, covered_reason=False)
    assert halted(desk, view, "cancel_reservation") and desk.db.get_hash() == before
    view = desk.run("cancel", reservation_id=target.reservation_id, covered_reason=True)
    assert view["finish_allowed"]
    assert desk.db.reservations[target.reservation_id].status == "cancelled"
    # A cancelled reservation is refused, not cancelled again.
    view = desk.run("cancel", reservation_id=target.reservation_id, covered_reason=True)
    assert view["halted"] and desk.calls.count(("cancel_reservation", "success")) == 1


FREE = {"basic_economy": 0, "economy": 1, "business": 2}
EXTRA = {"regular": 0, "silver": 1, "gold": 2}


def paid_bags(desk, target, total):
    """The paid bags the policy gives: those beyond the free allowance."""
    free = FREE[target.cabin] + EXTRA[desk.db.users[target.user_id].membership]
    return max(0, total - free * len(target.passengers))


def test_baggage_procedure_adds_bags_and_refuses_to_remove_them():
    desk = Desk()
    target = reservation(desk, lambda r: upcoming(r) and r.user_id == USER)
    # More bags than any membership and cabin carry free, so some are paid.
    total = target.total_baggages + 4 * len(target.passengers) + 2
    paid = paid_bags(desk, target, total)
    assert paid > 0
    # One paid bag fewer than the allowance leaves over is refused.
    before = desk.db.get_hash()
    view = desk.run(
        "update_baggages",
        reservation_id=target.reservation_id,
        total_baggages=total,
        nonfree_baggages=paid - 1,
        payment_id=CARD,
    )
    assert halted(desk, view, "update_reservation_baggages") and desk.db.get_hash() == before
    view = desk.run(
        "update_baggages",
        reservation_id=target.reservation_id,
        total_baggages=total,
        nonfree_baggages=paid,
        payment_id=CARD,
    )
    assert view["finish_allowed"], view
    assert (target.total_baggages, target.nonfree_baggages) == (total, paid)
    assert [name for name, _ in desk.calls[-3:]] == [
        "get_reservation_details",
        "get_user_details",
        "update_reservation_baggages",
    ]
    before = desk.db.get_hash()
    view = desk.run(
        "update_baggages",
        reservation_id=target.reservation_id,
        total_baggages=total - 1,
        nonfree_baggages=paid - 1,
        payment_id=CARD,
    )
    assert view["halted"] and desk.db.get_hash() == before
    assert desk.calls.count(("update_reservation_baggages", "success")) == 1


def test_passenger_procedure_keeps_the_passenger_count():
    desk = Desk()
    target = reservation(desk, lambda r: upcoming(r) and len(r.passengers) == 2)
    renamed = [
        {"first_name": "Ada", "last_name": "Byron", "dob": "1990-01-01"},
        {"first_name": "Alan", "last_name": "Turing", "dob": "1991-02-02"},
    ]
    before = desk.db.get_hash()
    view = desk.run(
        "update_passengers", reservation_id=target.reservation_id, passengers=renamed[:1]
    )
    assert halted(desk, view, "update_reservation_passengers") and desk.db.get_hash() == before
    view = desk.run("update_passengers", reservation_id=target.reservation_id, passengers=renamed)
    assert view["finish_allowed"]
    assert [p.first_name for p in target.passengers] == ["Ada", "Alan"]


def found(desk):
    """Flight lists returned by the searches recorded so far."""
    return [
        thaw(itinerary["flights"])
        for event in desk.bridge.session.history
        if event.request.tool.startswith("airline.search_") and event.outcome.result is not None
        for itinerary in thaw(event.outcome.result)["itineraries"]
    ]


def current(r):
    return [{"flight_number": f.flight_number, "date": f.date} for f in r.flights]


def one_way(desk, cabin="economy"):
    return reservation(
        desk,
        lambda r: upcoming(r)
        and r.user_id == USER
        and r.flight_type == "one_way"
        and r.cabin == cabin,
    )


def change(target, **changes):
    return {
        "reservation_id": target.reservation_id,
        "date": target.flights[0].date,
        "flights": current(target),
        "cabin": target.cabin,
        "payment_id": CARD,
        **changes,
    }


def test_cabin_procedure_changes_cabin_after_an_unflown_check():
    desk = Desk()
    target = one_way(desk)
    kept = current(target)
    view = desk.run(
        "change_cabin", reservation_id=target.reservation_id, cabin="business", payment_id=CARD
    )
    assert view["finish_allowed"], view
    assert target.cabin == "business" and current(target) == kept
    assert [name for name, _ in desk.calls] == [
        "get_reservation_details",
        "get_user_details",
        "check_no_flown",
        "update_reservation_flights",
    ]
    # The cabin is already business, and a certificate cannot pay for a change.
    before = desk.db.get_hash()
    for cabin, payment in (("business", CARD), ("economy", CERTIFICATE)):
        view = desk.run(
            "change_cabin", reservation_id=target.reservation_id, cabin=cabin, payment_id=payment
        )
        assert view["halted"] and desk.db.get_hash() == before


def direct(desk, origin, destination, date):
    """Available direct flights of a route and date, read from the native tool."""
    return [
        [{"flight_number": flight.flight_number, "date": date}]
        for flight in desk.env.tools.search_direct_flight(origin, destination, date)
    ]


def other_itinerary(desk, target):
    date = target.flights[0].date
    connecting = [
        [{"flight_number": flight.flight_number, "date": flight.date or date} for flight in pair]
        for pair in desk.env.tools.search_onestop_flight(target.origin, target.destination, date)
    ]
    options = direct(desk, target.origin, target.destination, date) + connecting
    return next(flights for flights in options if flights != current(target))


def test_flight_change_procedure_searches_the_route_itself():
    desk = Desk()
    target = one_way(desk)
    wanted = other_itinerary(desk, target)
    view = desk.run("change_oneway_flights", **change(target, flights=wanted))
    assert view["finish_allowed"], view
    assert current(target) == wanted and target.cabin == "economy"
    names = [name for name, _ in desk.calls]
    assert names[:4] == [
        "get_reservation_details",
        "get_user_details",
        "check_no_flown",
        "search_direct_flight",
    ]
    assert names[-1] == "update_reservation_flights" and names.count("update_reservation_flights") == 1


def test_flight_change_procedure_changes_flights_and_cabin_in_one_write():
    desk = Desk()
    target = one_way(desk)
    wanted = other_itinerary(desk, target)
    view = desk.run("change_oneway_flights", **change(target, flights=wanted, cabin="business"))
    assert view["finish_allowed"], view
    assert current(target) == wanted and target.cabin == "business"
    assert [name for name, _ in desk.calls].count("update_reservation_flights") == 1
    # A cabin that does not exist, and a cabin change once a flight has flown, are refused.
    before = desk.db.get_hash()
    view = desk.run("change_oneway_flights", **change(target, cabin="first"))
    assert view["halted"] and desk.db.get_hash() == before
    flown = reservation(
        desk,
        lambda r: r.flight_type == "one_way"
        and r.cabin == "economy"
        and r.status is None
        and any(
            desk.env.tools.get_flight_status(f.flight_number, f.date) == "landed" for f in r.flights
        ),
    )
    case = change(flown, cabin="business", payment_id=next(
        key for key, method in desk.db.users[flown.user_id].payment_methods.items()
        if method.source in ("credit_card", "gift_card")
    ))
    view = desk.run("change_oneway_flights", **case)
    assert view["halted"] and desk.db.get_hash() == before
    (reason,) = view["halt_reasons"]
    assert reason["conditions"][0]["tests"] == {"cabin == r.cabin": False, "unflown": False}


def test_flight_change_procedure_refuses_flights_no_search_lists_and_a_certificate():
    desk = Desk()
    target = one_way(desk)
    wanted = other_itinerary(desk, target)
    before = desk.db.get_hash()
    # The flights of another day are not in the search for this one.
    shifted = [{**flight, "date": "2024-05-30"} for flight in wanted]
    view = desk.run("change_oneway_flights", **change(target, flights=shifted))
    assert halted(desk, view, "update_reservation_flights") and desk.db.get_hash() == before
    view = desk.run(
        "change_oneway_flights", **change(target, flights=wanted, payment_id=CERTIFICATE)
    )
    assert halted(desk, view, "update_reservation_flights") and desk.db.get_hash() == before
    # A round trip has its own procedure.
    both_ways = reservation(
        desk, lambda r: upcoming(r) and r.flight_type == "round_trip" and r.cabin == "economy"
    )
    view = desk.run("change_oneway_flights", **change(both_ways))
    assert halted(desk, view, "update_reservation_flights") and desk.db.get_hash() == before


def legs(r):
    """The outbound and return flights of a round-trip reservation."""
    there = next(i for i, flight in enumerate(r.flights) if flight.destination == r.destination) + 1
    return current(r)[:there], current(r)[there:]


def test_round_trip_change_keeps_one_leg_and_searches_the_other():
    desk = Desk()

    def changeable(r):
        if not (upcoming(r) and r.flight_type == "round_trip" and r.cabin == "economy"):
            return False
        methods = desk.db.users[r.user_id].payment_methods
        outbound, inbound = legs(r)
        back = inbound[0]["date"]
        return (
            any(m.source == "credit_card" for m in methods.values())
            and len({flight.date for flight in r.flights}) > 1
            and any(option != inbound for option in direct(desk, r.destination, r.origin, back))
        )

    target = reservation(desk, changeable)
    card = next(
        key
        for key, method in desk.db.users[target.user_id].payment_methods.items()
        if method.source == "credit_card"
    )
    outbound, inbound = legs(target)
    back = inbound[0]["date"]
    wanted = next(o for o in direct(desk, target.destination, target.origin, back) if o != inbound)
    case = dict(
        reservation_id=target.reservation_id,
        outbound_date=outbound[0]["date"],
        outbound=outbound,
        return_date=back,
        inbound=wanted,
        cabin=target.cabin,
        payment_id=card,
    )
    view = desk.run("change_roundtrip_flights", **case)
    assert view["finish_allowed"], view
    assert current(target) == outbound + wanted
    # The kept leg is the reservation's own and is not searched again.
    searches = [
        thaw(event.request.arguments)
        for event in desk.bridge.session.history
        if event.request.tool.startswith("airline.search_")
    ]
    assert searches and all(search["origin"] == target.destination for search in searches)
    # A return that leaves before the outbound is refused.
    before = desk.db.get_hash()
    early = [{**flight, "date": "2024-05-16"} for flight in wanted]
    view = desk.run("change_roundtrip_flights", **{**case, "return_date": "2024-05-16", "inbound": early})
    assert view["halted"] and desk.db.get_hash() == before


def price(desk, flights, cabin, passengers, insurance="no", bags=0):
    fare = sum(
        desk.db.flights[f["flight_number"]].dates[f["date"]].prices[cabin] for f in flights
    )
    return fare * passengers + (30 * passengers if insurance == "yes" else 0) + 50 * bags


LEAVING = [
    {"flight_number": "HAT003", "date": "2024-05-22"},
    {"flight_number": "HAT140", "date": "2024-05-22"},
]


def booking(desk, flights, **changes):
    return {
        "user_id": USER,
        "origin": "LAS",
        "destination": "DFW",
        "date": flights[0]["date"],
        "cabin": "economy",
        "flights": flights,
        "passengers": [{"first_name": "Mei", "last_name": "Hernandez", "dob": "1981-01-11"}],
        "payment_methods": [{"payment_id": CARD, "amount": price(desk, flights, "economy", 1)}],
        "total_baggages": 0,
        "nonfree_baggages": 0,
        "insurance": "no",
        **changes,
    }


def test_booking_procedure_searches_the_route_and_books_a_listed_itinerary():
    desk = Desk()
    count = len(desk.db.users[USER].reservations)
    before = desk.db.get_hash()
    # The flights of another day are in no search result for this one.
    shifted = [{**flight, "date": "2024-05-23"} for flight in LEAVING]
    view = desk.run("book_oneway", **{**booking(desk, LEAVING), "flights": shifted})
    assert halted(desk, view, "book_reservation") and desk.db.get_hash() == before
    view = desk.run("book_oneway", **booking(desk, LEAVING))
    assert view["finish_allowed"], view
    assert desk.calls[-1] == ("book_reservation", "success")
    assert len(desk.db.users[USER].reservations) == count + 1
    booked = desk.db.reservations[desk.db.users[USER].reservations[-1]]
    assert booked.flight_type == "one_way" and current(booked) == LEAVING
    # The connecting itinerary is found by the second search, made only when needed.
    names = [name for name, _ in desk.calls]
    assert names[-4:] == [
        "search_direct_flight",
        "search_onestop_flight",
        "get_user_details",
        "book_reservation",
    ]


def test_booking_procedure_refuses_payments_the_profile_cannot_cover():
    desk = Desk()
    total = price(desk, LEAVING, "economy", 1)
    before = desk.db.get_hash()
    refused = [
        # The gift card holds 98 dollars.
        [{"payment_id": GIFT, "amount": total}],
        # The same certificate twice: the native tool would consume it and then fail.
        [
            {"payment_id": CERTIFICATE, "amount": 100},
            {"payment_id": CERTIFICATE, "amount": total - 100},
        ],
        [{"payment_id": "credit_card_0", "amount": total}],
    ]
    for payments in refused:
        view = desk.run("book_oneway", **booking(desk, LEAVING, payment_methods=payments))
        assert halted(desk, view, "book_reservation") and desk.db.get_hash() == before


def test_booking_procedure_charges_only_bags_beyond_the_free_allowance():
    desk = Desk()
    free = FREE["economy"] + EXTRA[desk.db.users[USER].membership]

    def bags(total, paid):
        amount = price(desk, LEAVING, "economy", 1, bags=paid)
        return booking(
            desk,
            LEAVING,
            total_baggages=total,
            nonfree_baggages=paid,
            payment_methods=[{"payment_id": CARD, "amount": amount}],
        )

    before = desk.db.get_hash()
    # A free bag charged, and a bag beyond the allowance not charged.
    for total, paid in ((free, 1), (free + 1, 0)) if free else ((1, 0),):
        view = desk.run("book_oneway", **bags(total, paid))
        assert halted(desk, view, "book_reservation") and desk.db.get_hash() == before
    view = desk.run("book_oneway", **bags(free + 1, 1))
    assert view["finish_allowed"], view
    booked = desk.db.reservations[desk.db.users[USER].reservations[-1]]
    assert (booked.total_baggages, booked.nonfree_baggages) == (free + 1, 1)


def test_round_trip_booking_searches_both_legs_and_orders_them():
    desk = Desk()
    # ATL and DFW have direct flights both ways on these days.
    leaving = direct(desk, "ATL", "DFW", "2024-05-22")[0]
    returning = direct(desk, "DFW", "ATL", "2024-05-24")[0]
    flights = leaving + returning
    case = {
        **booking(desk, leaving),
        "origin": "ATL",
        "destination": "DFW",
        "outbound_date": "2024-05-22",
        "return_date": "2024-05-24",
        "outbound": leaving,
        "inbound": returning,
        "payment_methods": [{"payment_id": CARD, "amount": price(desk, flights, "economy", 1)}],
    }
    del case["date"], case["flights"]
    view = desk.run("book_roundtrip", **case)
    assert view["finish_allowed"], view
    booked = desk.db.reservations[desk.db.users[USER].reservations[-1]]
    assert booked.flight_type == "round_trip" and current(booked) == flights
    # A return on a day before the outbound is refused.
    before = desk.db.get_hash()
    earlier = direct(desk, "DFW", "ATL", "2024-05-20")[0]
    view = desk.run(
        "book_roundtrip", **{**case, "return_date": "2024-05-20", "inbound": earlier}
    )
    assert view["halted"] and desk.db.get_hash() == before


def delayed(desk):
    """A business reservation with a delayed flight and no flown or cancelled one."""

    def status(r):
        return [desk.env.tools.get_flight_status(f.flight_number, f.date) for f in r.flights]

    target = reservation(
        desk,
        lambda r: r.status is None
        and r.cabin == "business"
        and "delayed" in status(r)
        and all(s in ("available", "on time", "delayed") for s in status(r)),
    )
    flight = target.flights[status(target).index("delayed")]
    return target, flight


def test_delay_compensation_needs_a_recorded_change_or_cancellation():
    desk = Desk()
    target, flight = delayed(desk)
    case = dict(
        user_id=target.user_id,
        reservation_id=target.reservation_id,
        flight_number=flight.flight_number,
        date=flight.date,
    )
    # The procedure for cancelled flights pays nothing for a delay.
    before = desk.db.get_hash()
    view = desk.run("compensate", **case)
    assert halted(desk, view, "send_certificate") and desk.db.get_hash() == before
    # The delay certificate follows a change or cancellation the history shows.
    recorded = len(desk.calls)
    outcome = desk.run("compensate_delay", **case)
    assert unproved(outcome, "tau2.cert_cancelled_flight_amount.spec")
    assert len(desk.calls) == recorded
    view = desk.run("cancel", reservation_id=target.reservation_id, covered_reason=False)
    assert view["finish_allowed"], view
    methods = desk.db.users[target.user_id].payment_methods
    held = set(methods)
    view = desk.run("compensate_delay", **case)
    assert view["finish_allowed"], view
    (added,) = set(methods) - held
    assert methods[added].amount == 50 * len(target.passengers)


def test_delayed_cancellation_cancels_and_compensates_in_one_procedure():
    desk = Desk()
    target, flight = delayed(desk)
    methods = desk.db.users[target.user_id].payment_methods
    held = set(methods)
    case = dict(
        reservation_id=target.reservation_id,
        covered_reason=False,
        flight_number=flight.flight_number,
        date=flight.date,
    )
    view = desk.run("cancel_delayed", **case)
    assert view["finish_allowed"], view
    assert desk.db.reservations[target.reservation_id].status == "cancelled"
    (added,) = set(methods) - held
    assert methods[added].amount == 50 * len(target.passengers)
    names = [name for name, _ in desk.calls]
    assert names.index("cancel_reservation") < names.index("send_certificate")
    # A flight that is not delayed gets neither.
    other = Desk()
    calm = reservation(
        other,
        lambda r: upcoming(r)
        and r.cabin == "business"
        and other.env.tools.get_flight_status(r.flights[0].flight_number, r.flights[0].date)
        == "available",
    )
    before = other.db.get_hash()
    view = other.run(
        "cancel_delayed",
        reservation_id=calm.reservation_id,
        covered_reason=False,
        flight_number=calm.flights[0].flight_number,
        date=calm.flights[0].date,
    )
    assert view["halted"] and other.db.get_hash() == before
    assert all(name not in ("cancel_reservation", "send_certificate") for name, _ in other.calls)


def test_compensation_procedure_pays_the_fixed_amount_for_a_cancelled_flight():
    desk = Desk()

    def status(r):
        return [desk.env.tools.get_flight_status(f.flight_number, f.date) for f in r.flights]

    def eligible(r):
        user = desk.db.users[r.user_id]
        return r.cabin == "business" or r.insurance == "yes" or user.membership in ("silver", "gold")

    target = reservation(desk, lambda r: "cancelled" in status(r) and eligible(r))
    flight = target.flights[status(target).index("cancelled")]
    methods = desk.db.users[target.user_id].payment_methods
    held = set(methods)
    view = desk.run(
        "compensate",
        user_id=target.user_id,
        reservation_id=target.reservation_id,
        flight_number=flight.flight_number,
        date=flight.date,
    )
    assert view["finish_allowed"], view
    (added,) = set(methods) - held
    assert methods[added].amount == 100 * len(target.passengers)

    # A flight that is neither cancelled nor delayed earns nothing.
    other = reservation(
        desk, lambda r: eligible(r) and status(r)[0] == "available" and r.user_id != target.user_id
    )
    before = desk.db.get_hash()
    view = desk.run(
        "compensate",
        user_id=other.user_id,
        reservation_id=other.reservation_id,
        flight_number=other.flights[0].flight_number,
        date=other.flights[0].date,
    )
    assert view["halted"] and desk.db.get_hash() == before
    assert desk.calls.count(("send_certificate", "success")) == 1


def proposed(source):
    """Verify a plan that uses the library, against an empty history."""
    return Bridge(shared_engine(), lambda kind, value: None).propose(source=source)


OWN_CANCELLATION = '''def run() -> bool:
    r = tool("airline.get_reservation_details", reservation_id="OWN")
    if len(r.flights) > 0 and r.status == "" and r.cabin == "business":
        unflown = tool("airline.check_no_flown", flights=r.flights)
        if unflown:
            other = invoke("airline.cancel", reservation_id="OTHER", covered_reason=False)
            mine = tool("airline.cancel_reservation", reservation_id="OWN")
            return True
    halt()
'''


def test_a_caller_keeps_its_own_evidence_across_a_procedure_for_another_reservation():
    # The procedure's effect clause says that it attempts to cancel only the
    # reservation it was given, so the caller's lookup of its own stays fresh.
    outcome = proposed(OWN_CANCELLATION)
    assert outcome["proved"], outcome
    # For the same reservation the procedure's cancellation makes the lookup stale.
    outcome = proposed(OWN_CANCELLATION.replace('"OTHER"', '"OWN"'))
    assert unproved(outcome, "tau2.cancel_no_flown_segments.spec")


def test_a_caller_can_rely_on_the_returned_record():
    source = '''def run() -> bool:
    updated = invoke("airline.update_passengers", reservation_id="R", passengers=[{"first_name": "Ada", "last_name": "Byron", "dob": "1990-01-01"}])
    assert updated.reservation_id == "R"
    return True
'''
    outcome = proposed(source)
    assert outcome["proved"], outcome
    outcome = proposed(source.replace('reservation_id == "R"', 'cabin == "business"'))
    assert not outcome["proved"]
