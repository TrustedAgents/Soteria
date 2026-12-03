"""Application-owned reusable plans; no benchmark task answers.

Observation plans gather evidence. Procedure plans perform one guarded write: they
read what the formal rules require to be fresh, test the rules' conditions on those
readings, and halt when a condition does not hold. Each gathers its own evidence,
searches included, so it is verified once for every input (a certificate) and a
use is admitted from that certificate. The one exception is ``compensate_delay``,
whose rule asks for an earlier change or cancellation in the session; it is
verified at each use against the session history. The procedures encode only the
formal specifications. Customer confirmation and the other natural-language rules
remain the caller's responsibility.

Each procedure carries the contract of the prototype's sub-plan it replaces
(``plans/airline/*.plan``): it returns the write's result, and ``ensures`` states
what the prototype guaranteed of that output. A prototype precondition that a
guard here tests instead is not repeated: the procedure halts where the
prototype's caller had to comply. The effect clause adds what a caller needs about
the trace: the returned record is the result of this call's write, and every write
it attempts is for the named reservation or user.
"""

from dataclasses import replace

from soteria.authoring import effect_schema, parse_expression, parse_plan

from .catalog import FLIGHT, PASSENGER, PAYMENT, RESERVATION, TOOL_MAP

TYPES = {"Flight": FLIGHT, "Passenger": PASSENGER, "Payment": PAYMENT, "Reservation": RESERVATION}
NOW = "2024-05-15T15:00:00"  # The fixed benchmark clock used by the cancellation rule.

INSPECT_SOURCE = """def inspect(reservation_id: str) -> bool:
    r = tool("airline.get_reservation_details", reservation_id=reservation_id)
    if len(r.flights) > 0:
        unflown = tool("airline.check_no_flown", flights=r.flights)
        uncancelled = tool("airline.check_no_cancelled", flights=r.flights)
    age = tool("airline.hours_difference", date_from=r.created_at, date_to="2024-05-15T15:00:00")
    return True
"""
# A customer names cities; the search tools take airport codes.
AIRPORTS_SOURCE = """def airports() -> bool:
    listed = tool("airline.list_all_airports")
    return True
"""
# The route condition is the plan's precondition (SEARCH_REQUIRES), so the plan is
# certified once for every route rather than proved again for each binding.
SEARCH_SOURCE = """def search(origin: str, destination: str, date: str) -> bool:
    # requires origin != destination
    direct = tool("airline.search_direct_flight", origin=origin, destination=destination, date=date)
    connecting = tool("airline.search_onestop_flight", origin=origin, destination=destination, date=date)
    return True
"""

# covered_reason is the caller's statement that the customer's reason is one the
# travel insurance covers; insurance alone does not permit the cancellation here.
CANCEL_SOURCE = f"""def cancel(reservation_id: str, covered_reason: bool) -> Reservation:
    r = tool("airline.get_reservation_details", reservation_id=reservation_id)
    if r.status == "" and len(r.flights) > 0:
        unflown = tool("airline.check_no_flown", flights=r.flights)
        uncancelled = tool("airline.check_no_cancelled", flights=r.flights)
        age = tool("airline.hours_difference", date_from=r.created_at, date_to="{NOW}")
        if unflown and (r.cabin == "business" or (r.insurance == "yes" and covered_reason) or not uncancelled or (age >= 0 and age <= 86400)):
            cancelled = tool("airline.cancel_reservation", reservation_id=reservation_id)
            return cancelled
    halt()
"""


def _allowance(membership, cabin, passengers, indent):
    """Halt unless the paid bags are exactly those beyond the free allowance.

    One block for each number of free bags, with the arithmetic as nested single
    comparisons rather than one condition. Of the forms tried, this one gave the
    fastest certificate for ``update_baggages``: 2.7 s, against 5.5 s for one
    condition over everything. Before the freshness check of a chain was stated
    once (VERIFICATION_PLAN.md, D29) that condition took over a minute.
    """
    lines, memberships = [], ("regular", "silver", "gold")
    cabins = ("basic_economy", "economy", "business")
    for free in range(5):
        who = " or ".join(
            f'({membership} == "{member}" and {cabin} == "{name}")'
            for extra, member in enumerate(memberships)
            for base, name in enumerate(cabins)
            if base + extra == free
        )
        limit = f"{free} * len({passengers})"
        lines += [
            f"if {who}:",
            f"    if total_baggages <= {limit}:",
            "        if nonfree_baggages != 0:",
            "            halt()",
            "    else:",
            f"        if nonfree_baggages != total_baggages - {limit}:",
            "            halt()",
        ]
    known = " and ".join(
        "(" + " or ".join(f'{name} == "{value}"' for value in values) + ")"
        for name, values in ((membership, memberships), (cabin, cabins))
    )
    return "\n".join(indent + line for line in lines), known


BAG_CHECKS, BAG_KNOWN = _allowance("u.membership", "r.cabin", "r.passengers", " " * 8)
# The paid bags follow from the owner's membership and the reservation's cabin, so
# the caller's count is accepted only when it is the one the policy gives.
BAGGAGES_SOURCE = f"""def update_baggages(reservation_id: str, total_baggages: int, nonfree_baggages: int, payment_id: str) -> Reservation:
    r = tool("airline.get_reservation_details", reservation_id=reservation_id)
    if r.status == "" and nonfree_baggages >= 0 and nonfree_baggages <= total_baggages and total_baggages >= r.total_baggages and nonfree_baggages >= r.nonfree_baggages:
        u = tool("airline.get_user_details", user_id=r.user_id)
{BAG_CHECKS}
        if {BAG_KNOWN}:
            updated = tool("airline.update_reservation_baggages", reservation_id=reservation_id, total_baggages=total_baggages, nonfree_baggages=nonfree_baggages, payment_id=payment_id)
            return updated
    halt()
"""
PASSENGERS_SOURCE = """def update_passengers(reservation_id: str, passengers: list[Passenger]) -> Reservation:
    r = tool("airline.get_reservation_details", reservation_id=reservation_id)
    if r.status == "" and len(passengers) >= 1 and len(passengers) == len(r.passengers):
        updated = tool("airline.update_reservation_passengers", reservation_id=reservation_id, passengers=passengers)
        return updated
    halt()
"""
PAYABLE = 'any(m.payment_id == payment_id and (m.source == "gift_card" or m.source == "credit_card") for m in u.payment_methods)'
# The flight list is taken from the fresh reservation, so no search is needed.
CABIN_SOURCE = f"""def change_cabin(reservation_id: str, cabin: str, payment_id: str) -> Reservation:
    r = tool("airline.get_reservation_details", reservation_id=reservation_id)
    if r.status == "" and len(r.flights) > 0 and cabin != r.cabin and (cabin == "basic_economy" or cabin == "economy" or cabin == "business"):
        u = tool("airline.get_user_details", user_id=r.user_id)
        if {PAYABLE}:
            unflown = tool("airline.check_no_flown", flights=r.flights)
            if unflown:
                updated = tool("airline.update_reservation_flights", reservation_id=reservation_id, cabin=cabin, flights=r.flights, payment_id=payment_id)
                return updated
    halt()
"""
def _unique(flights):
    """No dated flight is listed twice."""
    return (
        f"all(count(g.flight_number == f.flight_number and g.date == f.date for g in {flights}) == 1"
        f" for f in {flights})"
    )


def _searched(found, flights, origin, destination, date, indent):
    """Search the route and date, direct first; halt unless a result lists ``flights``."""
    return f"""{indent}{found} = tool("airline.search_direct_flight", origin={origin}, destination={destination}, date={date})
{indent}if not any(i.flights == {flights} for i in {found}.itineraries):
{indent}    {found} = tool("airline.search_onestop_flight", origin={origin}, destination={destination}, date={date})
{indent}    if not any(i.flights == {flights} for i in {found}.itineraries):
{indent}        halt()"""


def _nested(conditions, last, pad):
    """One ``if`` per condition, each inside the one before, then ``last``."""
    lines = [" " * (pad + 4 * depth) + f"if {text}:" for depth, text in enumerate(conditions)]
    return "\n".join(lines + [" " * (pad + 4 * len(conditions)) + line for line in last])


def _payment_conditions():
    """The payment rules of a booking, one condition each."""
    known = "all(any(m.payment_id == p.payment_id for m in u.payment_methods) for p in payment_methods)"
    within = [
        f'all(all(m.payment_id != p.payment_id or m.source != "{kind}" or (100 * p.amount <= m.balance_cents and count(q.payment_id == p.payment_id for q in payment_methods) == 1) for m in u.payment_methods) for p in payment_methods)'
        for kind in ("gift_card", "certificate")
    ]
    limits = [
        f'count(any(m.payment_id == p.payment_id and m.source == "{kind}" for m in u.payment_methods) for p in payment_methods) <= {maximum}'
        for kind, maximum in (("gift_card", 3), ("certificate", 1), ("credit_card", 1))
    ]
    return [known, *within, *limits]


def _booking(flight_type, flights, pad):
    """Read the user, test the bag and payment rules, and book ``flights``."""
    checks, known = _allowance("u.membership", "cabin", "passengers", " " * pad)
    call = [
        f'booked = tool("airline.book_reservation", user_id=user_id, origin=origin, destination=destination, flight_type="{flight_type}", cabin=cabin, flights={flights}, passengers=passengers, payment_methods=payment_methods, total_baggages=total_baggages, nonfree_baggages=nonfree_baggages, insurance=insurance)',
        "return booked",
    ]
    conditions = [
        known,
        "len(payment_methods) >= 1",
        "all(p.amount > 0 for p in payment_methods)",
        *_payment_conditions(),
    ]
    return f"""{" " * pad}u = tool("airline.get_user_details", user_id=user_id)
{checks}
{_nested(conditions, call, pad)}"""


# A booking searches its own route, so the itinerary rule is met by its own calls:
# the caller's flights are accepted only if one search result lists exactly them.
# The paid bags must be the count the policy gives for this user and cabin.
_TRAVELLERS = "cabin: str, passengers: list[Passenger], payment_methods: list[Payment], total_baggages: int, nonfree_baggages: int, insurance: str"
BOOK_ONEWAY_SOURCE = f"""def book_oneway(user_id: str, origin: str, destination: str, date: str, flights: list[Flight], {_TRAVELLERS}) -> Reservation:
    if {_unique("flights")}:
{_searched("found", "flights", "origin", "destination", "date", " " * 8)}
{_booking("one_way", "flights", 8)}
    halt()
"""
# The return may not leave before the outbound arrives.
_PAIRED = "any(o.flights == outbound and any(n.flights == inbound and o.end_day <= n.start_day for n in returning.itineraries) for o in leaving.itineraries)"
BOOK_ROUNDTRIP_SOURCE = f"""def book_roundtrip(user_id: str, origin: str, destination: str, outbound_date: str, return_date: str, outbound: list[Flight], inbound: list[Flight], {_TRAVELLERS}) -> Reservation:
    if {_unique("concat(outbound, inbound)")}:
{_searched("leaving", "outbound", "origin", "destination", "outbound_date", " " * 8)}
{_searched("returning", "inbound", "destination", "origin", "return_date", " " * 8)}
        if {_PAIRED}:
{_booking("round_trip", "concat(outbound, inbound)", 12)}
    halt()
"""
# The prototype's booking sub-plans require these of their caller.
BOOK_REQUIRES = (
    "args.origin != args.destination and "
    "(args.cabin == 'basic_economy' or args.cabin == 'economy' or args.cabin == 'business') and "
    "len(args.passengers) >= 1 and len(args.passengers) <= 5 and args.total_baggages >= 0 and "
    "args.nonfree_baggages >= 0 and args.nonfree_baggages <= args.total_baggages and "
    "(args.insurance == 'yes' or args.insurance == 'no')"
)

# A flight change searches the reservation's own route for the new flights. The
# cabin stays; change_cabin changes it.
_CHANGEABLE = 'r.status == "" and (r.cabin == "economy" or r.cabin == "business") and r.origin != r.destination'
_CABIN = '(cabin == "basic_economy" or cabin == "economy" or cabin == "business")'


_ONEWAY_TAIL = f"""{_searched("found", "flights", "r.origin", "r.destination", "date", " " * 24)}
                        updated = tool("airline.update_reservation_flights", reservation_id=reservation_id, cabin=cabin, flights=flights, payment_id=payment_id)
                        return updated"""
# A flight change searches the reservation's own route for the new flights. It
# takes the cabin the reservation is to have afterwards, since the tool, and a
# customer, change flights and cabin in one step. A different cabin needs the
# unflown check that a cabin change needs. The check is a read and is always made,
# so one body serves both cases; its result matters only when the cabin changes.
_UNFLOWN = 'unflown = tool("airline.check_no_flown", flights=r.flights)'
CHANGE_ONEWAY_SOURCE = f"""def change_oneway_flights(reservation_id: str, date: str, flights: list[Flight], cabin: str, payment_id: str) -> Reservation:
    r = tool("airline.get_reservation_details", reservation_id=reservation_id)
    if {_CHANGEABLE} and r.flight_type == "one_way" and {_CABIN}:
        u = tool("airline.get_user_details", user_id=r.user_id)
        if {PAYABLE}:
            if {_unique("flights")}:
                if len(r.flights) > 0:
                    {_UNFLOWN}
                    if cabin == r.cabin or unflown:
{_ONEWAY_TAIL}
    halt()
"""


def _leg(name, flights, origin, destination, date, indent):
    """A leg the reservation already has needs no search; a new one is searched."""
    kept = f"any(i.flights == {flights} and i.origin == r.{origin} and i.destination == r.{destination} for i in {name})"
    return f"""{indent}{name} = r.itineraries
{indent}if not {kept}:
{indent}    found = tool("airline.search_direct_flight", origin=r.{origin}, destination=r.{destination}, date={date})
{indent}    {name} = found.itineraries
{indent}    if not any(i.flights == {flights} for i in {name}):
{indent}        found = tool("airline.search_onestop_flight", origin=r.{origin}, destination=r.{destination}, date={date})
{indent}        {name} = found.itineraries
{indent}        if not any(i.flights == {flights} for i in {name}):
{indent}            halt()"""


_LEGS_PAIRED = (
    "any(o.flights == outbound and o.origin == r.origin and o.destination == r.destination and "
    "any(n.flights == inbound and n.origin == r.destination and n.destination == r.origin and "
    "o.end_day <= n.start_day for n in returning) for o in leaving)"
)
_ROUNDTRIP_TAIL = f"""{_leg("leaving", "outbound", "origin", "destination", "outbound_date", " " * 28)}
{_leg("returning", "inbound", "destination", "origin", "return_date", " " * 28)}
                            if {_LEGS_PAIRED}:
                                updated = tool("airline.update_reservation_flights", reservation_id=reservation_id, cabin=cabin, flights=concat(outbound, inbound), payment_id=payment_id)
                                return updated"""
CHANGE_ROUNDTRIP_SOURCE = f"""def change_roundtrip_flights(reservation_id: str, outbound_date: str, outbound: list[Flight], return_date: str, inbound: list[Flight], cabin: str, payment_id: str) -> Reservation:
    r = tool("airline.get_reservation_details", reservation_id=reservation_id)
    if {_CHANGEABLE} and r.flight_type == "round_trip" and {_CABIN}:
        u = tool("airline.get_user_details", user_id=r.user_id)
        if {PAYABLE}:
            if len(outbound) >= 1 and len(inbound) >= 1:
                if {_unique("concat(outbound, inbound)")}:
                    if len(r.flights) > 0:
                        {_UNFLOWN}
                        if cabin == r.cabin or unflown:
{_ROUNDTRIP_TAIL}
    halt()
"""


_LISTED = "any(f.flight_number == flight_number and f.date == date for f in {r}.flights)"
_ELIGIBLE = '({u}.membership == "silver" or {u}.membership == "gold" or {r}.insurance == "yes" or {r}.cabin == "business")'


# The amount is fixed by the rule. The two cases are separate procedures because
# only the first can be proved from its own calls: the certificate for a delay
# follows a change or cancellation of the reservation, which the session history
# must show.
def _compensation(name, status, amount):
    return f"""def {name}(user_id: str, reservation_id: str, flight_number: str, date: str) -> bool:
    r = tool("airline.get_reservation_details", reservation_id=reservation_id)
    u = tool("airline.get_user_details", user_id=user_id)
    if r.user_id == user_id and len(r.passengers) > 0 and {_LISTED.format(r="r")} and {_ELIGIBLE.format(u="u", r="r")}:
        status = tool("airline.get_flight_status", flight_number=flight_number, date=date)
        if status == "{status}":
            sent = tool("airline.send_certificate", user_id=user_id, amount={amount} * len(r.passengers))
            return True
    halt()
"""


COMPENSATE_SOURCE = _compensation("compensate", "cancelled", 100)
COMPENSATE_DELAY_SOURCE = _compensation("compensate_delay", "delayed", 50)
# A delayed flight, cancelled and compensated in one procedure, so the change or
# cancellation that the delay certificate needs is among its own calls.
CANCEL_DELAYED_SOURCE = f"""def cancel_delayed(reservation_id: str, covered_reason: bool, flight_number: str, date: str) -> bool:
    r = tool("airline.get_reservation_details", reservation_id=reservation_id)
    if r.status == "" and len(r.flights) > 0 and {_LISTED.format(r="r")}:
        status = tool("airline.get_flight_status", flight_number=flight_number, date=date)
        if status == "delayed":
            before = tool("airline.get_user_details", user_id=r.user_id)
            if {_ELIGIBLE.format(u="before", r="r")}:
                unflown = tool("airline.check_no_flown", flights=r.flights)
                uncancelled = tool("airline.check_no_cancelled", flights=r.flights)
                age = tool("airline.hours_difference", date_from=r.created_at, date_to="{NOW}")
                if unflown and (r.cabin == "business" or (r.insurance == "yes" and covered_reason) or not uncancelled or (age >= 0 and age <= 86400)):
                    cancelled = tool("airline.cancel_reservation", reservation_id=reservation_id)
                    after = tool("airline.get_reservation_details", reservation_id=reservation_id)
                    u = tool("airline.get_user_details", user_id=after.user_id)
                    if len(after.passengers) > 0 and {_LISTED.format(r="after")} and {_ELIGIBLE.format(u="u", r="after")}:
                        sent = tool("airline.send_certificate", user_id=after.user_id, amount=50 * len(after.passengers))
                        return True
    halt()
"""

# Every reservation of a profile, so a trip the customer describes can be found
# without asking for its identifier. The bound covers the largest profile of the
# benchmark data (13 reservations).
PROFILE_LIMIT = 16
READ_SOURCE = """def read_reservation(reservation_id: str) -> Reservation:
    r = tool("airline.get_reservation_details", reservation_id=reservation_id)
    return r
"""
RESERVATIONS_SOURCE = f"""def user_reservations(user_id: str) -> list[Reservation]:
    u = tool("airline.get_user_details", user_id=user_id)
    if len(u.reservations) <= {PROFILE_LIMIT}:
        found = foreach("airline.read_reservation", u.reservations, args={{"reservation_id": item}}, max_items={PROFILE_LIMIT})
        return found
    halt()
"""

SEARCH_REQUIRES = "args.origin != args.destination"


def _plan(source, name, requires=None, ensures=None, effect=None, plans=()):
    plan = parse_plan(
        source,
        plan_id="airline." + name,
        tools=TOOL_MAP,
        types=TYPES,
        plans={item.id: item for item in plans},
    ).plan
    contract = plan.contract
    if requires is not None:
        contract = replace(contract, requires=parse_expression(requires, {"args": plan.parameters}))
    if ensures is not None:
        schema = {"args": plan.parameters, "result": plan.result}
        contract = replace(contract, ensures=parse_expression(ensures, schema))
    if effect is not None:
        schema = effect_schema(TOOL_MAP, plan.parameters, plan.result)
        contract = replace(contract, effect=parse_expression(effect, schema))
    return replace(plan, contract=contract)


def _writes(tool, key):
    """This call's write: one row, for the named record, whose result is returned."""
    log = f'["airline.{tool}"]'
    return (
        f"all(w.args.{key} == args.{key} for w in added.attempts{log}) and "
        f"any(w.args.{key} == args.{key} and w.result == result for w in added.results{log})"
    )


SAME_RESERVATION = "result.reservation_id == args.reservation_id"
BOOKED = " and ".join(
    f"result.{name} == args.{name}"
    for name in (
        "user_id",
        "origin",
        "destination",
        "cabin",
        "total_baggages",
        "nonfree_baggages",
        "insurance",
    )
)
# The prototype's compensation sub-plan guarantees a positive amount.
CERTIFICATE = 'any(s.args.user_id == args.user_id and s.args.amount > 0 for s in added.results["airline.send_certificate"])'
# The delayed cancellation sends it to the reservation's owner, and cancels only
# the reservation it was given.
CANCELLED_AND_SENT = (
    'any(s.args.amount > 0 for s in added.results["airline.send_certificate"]) and '
    'all(w.args.reservation_id == args.reservation_id for w in added.attempts["airline.cancel_reservation"])'
)

INSPECT = _plan(INSPECT_SOURCE, "inspect_reservation")
SEARCH = _plan(SEARCH_SOURCE, "search_route", SEARCH_REQUIRES)
READ = _plan(READ_SOURCE, "read_reservation", ensures=SAME_RESERVATION)
RESERVATIONS = _plan(RESERVATIONS_SOURCE, "user_reservations", plans=(READ,))
AIRPORTS = _plan(AIRPORTS_SOURCE, "airports")
OBSERVATIONS = (INSPECT, SEARCH, READ, RESERVATIONS, AIRPORTS)
PROCEDURES = (
    _plan(
        CANCEL_SOURCE,
        "cancel",
        ensures='result.status == "cancelled"',
        effect=_writes("cancel_reservation", "reservation_id"),
    ),
    _plan(
        BAGGAGES_SOURCE,
        "update_baggages",
        ensures=SAME_RESERVATION
        + " and result.total_baggages == args.total_baggages and result.nonfree_baggages == args.nonfree_baggages",
        effect=_writes("update_reservation_baggages", "reservation_id"),
    ),
    _plan(
        PASSENGERS_SOURCE,
        "update_passengers",
        ensures=SAME_RESERVATION,
        effect=_writes("update_reservation_passengers", "reservation_id"),
    ),
    _plan(
        CABIN_SOURCE,
        "change_cabin",
        ensures=SAME_RESERVATION + " and result.cabin == args.cabin",
        effect=_writes("update_reservation_flights", "reservation_id"),
    ),
    _plan(
        CHANGE_ONEWAY_SOURCE,
        "change_oneway_flights",
        ensures=SAME_RESERVATION + " and result.cabin == args.cabin",
        effect=_writes("update_reservation_flights", "reservation_id"),
    ),
    _plan(
        CHANGE_ROUNDTRIP_SOURCE,
        "change_roundtrip_flights",
        ensures=SAME_RESERVATION + " and result.cabin == args.cabin",
        effect=_writes("update_reservation_flights", "reservation_id"),
    ),
    _plan(
        BOOK_ONEWAY_SOURCE,
        "book_oneway",
        BOOK_REQUIRES,
        BOOKED + " and result.flight_type == 'one_way'",
        _writes("book_reservation", "user_id"),
    ),
    _plan(
        BOOK_ROUNDTRIP_SOURCE,
        "book_roundtrip",
        BOOK_REQUIRES,
        BOOKED + " and result.flight_type == 'round_trip'",
        _writes("book_reservation", "user_id"),
    ),
    _plan(COMPENSATE_SOURCE, "compensate", effect=CERTIFICATE),
    _plan(COMPENSATE_DELAY_SOURCE, "compensate_delay", effect=CERTIFICATE),
    _plan(CANCEL_DELAYED_SOURCE, "cancel_delayed", effect=CANCELLED_AND_SENT),
)


class AirlinePlans:
    namespace, version, types = "tau2.airline.plans", "5", ()
    plans = OBSERVATIONS + PROCEDURES


# What each offered plan does and where it halts, for a planner that chooses among
# them. A plan without an entry is a helper of another one and is not offered.
PURPOSES = {
    "airline.user_reservations": "Read the user's profile and every reservation in it. Use it to "
    "find the reservation a customer describes by route or date, or to list a customer's trips. "
    "The raw profile also holds the account holder's date of birth, saved passengers and payment "
    "methods with their last digits and balances.",
    "airline.inspect_reservation": "Read a reservation and the facts the cancellation rules use: "
    "whether a flight has flown, whether one is cancelled, and the booking's age.",
    "airline.airports": "List every airport with its city and three-letter code. Use it to "
    "turn a city the customer names into the code a search or a booking takes; the customer "
    "need not know the code.",
    "airline.search_route": "Search direct and one-stop flights for a route and date. "
    "Requires origin != destination, both three-letter airport codes such as JFK "
    "(airline.airports gives the code of each city). Each listed price is for one passenger on one flight in one "
    "cabin: an itinerary costs the sum over its flights, times the number of passengers.",
    "airline.cancel": "Cancel a reservation. Reads it afresh and halts unless no flight has flown "
    "and it is business class, or insured with covered_reason true (the customer's reason is one "
    "the insurance covers), or has a cancelled flight, or was booked within the last 24 hours.",
    "airline.update_baggages": "Set a reservation's bag counts. Halts unless bags are only added "
    "and nonfree_baggages is exactly the number beyond the free allowance for the owner's "
    "membership and the cabin.",
    "airline.update_passengers": "Replace the passenger details of a reservation. Halts unless "
    "the number of passengers stays the same.",
    "airline.change_cabin": "Change the cabin of a whole reservation, keeping its flights. Halts "
    "if a flight has flown, or payment_id is not a gift card or credit card of the owner. Every "
    "flight is priced again at the price listed now for the new cabin: the charge or refund is "
    "that total minus the total paid, times the number of passengers.",
    "airline.change_oneway_flights": "Replace the flights of a one-way economy or business "
    "reservation with flights on date for the same route, and set its cabin: give cabin as the "
    "reservation is to have it afterwards (the current cabin to keep it). One write changes both. "
    "It searches the route itself and halts unless one search result lists exactly these flights, "
    "if the cabin changes and a flight has flown, or if payment_id is not a gift card or credit "
    "card of the owner. A flight kept in the same cabin keeps the price paid. Every other flight "
    "costs the price listed now in the cabin given, and when the cabin changes that is every "
    "flight of the reservation. The charge or refund is the new total minus the total paid, "
    "times the number of passengers.",
    "airline.change_roundtrip_flights": "Replace the flights of a round-trip economy or business "
    "reservation and set its cabin, as airline.change_oneway_flights does; the route stays. Give "
    "both legs, the unchanged one as it is. It searches each changed leg itself and halts unless "
    "a search result lists exactly that leg, if the return would leave before the outbound "
    "arrives, if the cabin changes and a flight has flown, or if payment_id is not a gift card or "
    "credit card of the owner. It charges as airline.change_oneway_flights does: with a new "
    "cabin, the unchanged leg is priced again too, so search that leg's route and date for its "
    "prices before quoting.",
    "airline.book_oneway": "Book a one-way reservation. It searches the route and date itself and "
    "halts unless one result lists exactly these flights, nonfree_baggages is exactly the number "
    "beyond the free allowance, and the payment methods are the user's, within balance, and at "
    "most three gift cards, one certificate and one credit card. Amounts are whole dollars and must "
    "add up to the price for all passengers. A passenger who is the account holder or a saved "
    "passenger has their details in the profile.",
    "airline.book_roundtrip": "Book a round trip: outbound flights on outbound_date and inbound "
    "flights on return_date, with the conditions of airline.book_oneway for each leg, bags and "
    "payment. Halts if the return would leave before the outbound arrives.",
    "airline.compensate": "Send a certificate of 100 dollars per passenger for a cancelled flight "
    "of the user's reservation. Halts unless the user is silver or gold, or the reservation is "
    "insured or business class, and the flight's status is cancelled.",
    "airline.compensate_delay": "Send a certificate of 50 dollars per passenger for a delayed "
    "flight, under the same conditions as airline.compensate. The reservation must already have "
    "been changed or cancelled in this conversation.",
    "airline.cancel_delayed": "For a delayed flight: cancel the reservation under the conditions "
    "of airline.cancel, then send its owner a certificate of 50 dollars per passenger. Halts "
    "unless the flight's status is delayed and the owner is silver or gold, or the reservation "
    "is insured or business class.",
}
