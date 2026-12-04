"""Application-owned schemas and contracts, independent of native clients."""

from soteria import Effects, Primitive, RecordType, SequenceType, ToolContract, ToolDefinition
from soteria.agent.evidence import RecordReference
from soteria.authoring import parse_expression

from .itineraries import search_structure

S, N, B = Primitive.STRING, Primitive.INT, Primitive.BOOL


def record(**fields):
    return RecordType(tuple(fields.items()))


FLIGHT = record(flight_number=S, date=S)
FLIGHTS = SequenceType(FLIGHT)
OBSERVED_SEGMENT = record(position=N, flight_number=S, date=S, origin=S, destination=S)
ITINERARY = record(
    origin=S,
    destination=S,
    start_day=N,
    end_day=N,
    flights=FLIGHTS,
    segments=SequenceType(OBSERVED_SEGMENT),
)
ITINERARIES = SequenceType(ITINERARY)
PASSENGER = record(first_name=S, last_name=S, dob=S)
PASSENGERS = SequenceType(PASSENGER)
PAYMENT = record(payment_id=S, amount=N)
PAYMENTS = SequenceType(PAYMENT)
METHOD = record(payment_id=S, source=S, balance_cents=N)
USER = record(
    user_id=S, membership=S, payment_methods=SequenceType(METHOD), reservations=SequenceType(S)
)
RESERVATION = record(
    reservation_id=S,
    user_id=S,
    origin=S,
    destination=S,
    flight_type=S,
    cabin=S,
    flights=FLIGHTS,
    itineraries=ITINERARIES,
    passengers=PASSENGERS,
    created_at=S,
    total_baggages=N,
    nonfree_baggages=N,
    insurance=S,
    status=S,
)
SEARCH = record(itineraries=ITINERARIES)
AIRPORTS = SequenceType(record(iata=S, city=S))


def define(
    name, parameters, result, requires="True", ensures="True", *, writes=False, description=""
):
    return ToolDefinition(
        "airline." + name,
        parameters,
        result,
        ToolContract(
            parse_expression(requires, {"args": parameters}),
            parse_expression(ensures, {"args": parameters, "result": result}),
        ),
        Effects(("airline",), ("airline",) if writes else ()),
        description,
    )


BAGS = "args.total_baggages >= 0 and args.nonfree_baggages >= 0 and args.nonfree_baggages <= args.total_baggages"
CABIN = "(args.cabin == 'basic_economy' or args.cabin == 'economy' or args.cabin == 'business')"
LOOKUP_POST = "result.reservation_id == args.reservation_id"
TOOL_LIST = (
    define("get_user_details", record(user_id=S), USER, ensures="result.user_id == args.user_id"),
    define("get_reservation_details", record(reservation_id=S), RESERVATION, ensures=LOOKUP_POST),
    define(
        "search_direct_flight",
        record(origin=S, destination=S, date=S),
        SEARCH,
        "args.origin != args.destination",
        search_structure(),
    ),
    define(
        "search_onestop_flight",
        record(origin=S, destination=S, date=S),
        SEARCH,
        "args.origin != args.destination",
        search_structure(),
    ),
    define("get_flight_status", FLIGHT, S, ensures="result != ''"),
    define(
        "check_no_flown",
        record(flights=FLIGHTS),
        B,
        "len(args.flights) >= 1",
        description="True only when every dated flight segment is unflown; rejects unknown statuses.",
    ),
    define("check_no_cancelled", record(flights=FLIGHTS), B, "len(args.flights) >= 1"),
    define(
        "hours_difference",
        record(date_from=S, date_to=S),
        N,
        description="Native response is hours; normalized plan result is exact integer SECONDS.",
    ),
    define(
        "book_reservation",
        record(
            user_id=S,
            origin=S,
            destination=S,
            flight_type=S,
            cabin=S,
            flights=FLIGHTS,
            passengers=PASSENGERS,
            payment_methods=PAYMENTS,
            total_baggages=N,
            nonfree_baggages=N,
            insurance=S,
        ),
        RESERVATION,
        f"args.origin != args.destination and (args.flight_type == 'one_way' or args.flight_type == 'round_trip') and {CABIN} and len(args.flights) >= 1 and len(args.passengers) >= 1 and len(args.passengers) <= 5 and len(args.payment_methods) >= 1 and all(p.amount > 0 for p in args.payment_methods) and {BAGS} and (args.insurance == 'yes' or args.insurance == 'no')",
        "result.reservation_id != '' and "
        + " and ".join(
            f"result.{f} == args.{f}"
            for f in (
                "user_id",
                "origin",
                "destination",
                "flight_type",
                "cabin",
                "flights",
                "total_baggages",
                "nonfree_baggages",
                "insurance",
            )
        ),
        writes=True,
    ),
    define(
        "cancel_reservation",
        record(reservation_id=S),
        RESERVATION,
        ensures="result.status == 'cancelled' and " + LOOKUP_POST,
        writes=True,
    ),
    define(
        "update_reservation_baggages",
        record(reservation_id=S, total_baggages=N, nonfree_baggages=N, payment_id=S),
        RESERVATION,
        BAGS,
        LOOKUP_POST
        + " and result.total_baggages == args.total_baggages and result.nonfree_baggages == args.nonfree_baggages",
        writes=True,
    ),
    define(
        "update_reservation_flights",
        record(reservation_id=S, cabin=S, flights=FLIGHTS, payment_id=S),
        RESERVATION,
        "len(args.flights) >= 1 and " + CABIN,
        LOOKUP_POST + " and result.cabin == args.cabin and result.flights == args.flights",
        writes=True,
    ),
    define(
        "update_reservation_passengers",
        record(reservation_id=S, passengers=PASSENGERS),
        RESERVATION,
        "len(args.passengers) >= 1",
        LOOKUP_POST,
        writes=True,
    ),
    define(
        "send_certificate",
        record(user_id=S, amount=N),
        S,
        "args.amount > 0",
        "result != ''",
        writes=True,
    ),
    define("calculate", record(expression=S), S, ensures="result != ''"),
    define("transfer_to_human_agents", record(summary=S), S, ensures="result != ''"),
    define("list_all_airports", record(), AIRPORTS),
)
TOOL_MAP = {tool.id: tool for tool in TOOL_LIST}
TOOLS = {tool.id.removeprefix("airline."): tool for tool in TOOL_LIST}
WRITES = frozenset(name for name, tool in TOOLS.items() if tool.effects.writes)
# Records a result names by identifier, and the read that fetches each: the
# planner is shown which of them it has not read yet.
REFERENCES = (
    RecordReference(
        "airline.get_user_details",
        ("reservations", "*"),
        "airline.get_reservation_details",
        "reservation_id",
    ),
)


class AirlineCatalog:
    namespace, version, types = "tau2.airline.tools", "2", ()
    tools = TOOL_LIST
