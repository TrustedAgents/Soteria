from soteria import Effects, Primitive, RecordType, SequenceType, ToolContract, ToolDefinition
from soteria.authoring import parse_expression

S, B = Primitive.STRING, Primitive.BOOL
CONTEXT = RecordType((("user_id", S), ("brief", S)))
IDENTITY = RecordType((("user_id", S),))
RESERVATION_ID = RecordType((("reservation_id", S),))
NAME = RecordType((("first_name", S), ("last_name", S)))
FLIGHT = RecordType(
    tuple(
        (key, S)
        for key in (
            "flight_number",
            "origin",
            "destination",
            "date",
            "departure",
            "arrival",
            "status",
        )
    )
)
FACTS = RecordType(
    (
        ("reservation_id", S),
        ("user_id", S),
        ("cabin", S),
        ("insurance", S),
        ("created_at", S),
        ("passengers", SequenceType(NAME)),
        ("flights", SequenceType(FLIGHT)),
    )
)
PROFILE = RecordType((("user_id", S), ("reservations", SequenceType(S))))
ELIGIBILITY = RecordType(
    (
        ("reservation_id", S),
        ("user_id", S),
        *(
            (key, B)
            for key in (
                "active",
                "no_flown",
                "within_24h",
                "airline_cancelled",
                "business",
                "covered_reason",
                "eligible",
            )
        ),
    )
)
CONFIRMATION = RecordType((("reservation_id", S), ("confirmed", B), ("details", S)))


def contract(expression, arguments, result):
    return ToolContract(ensures=parse_expression(expression, {"args": arguments, "result": result}))


PROFILE_TOOL = ToolDefinition(
    "tau.profile",
    IDENTITY,
    PROFILE,
    contract("result.user_id == args.user_id and len(result.reservations) <= 7", IDENTITY, PROFILE),
    Effects(("booking_facts",), ()),
    "Look up the user's reservation IDs; at most seven in this subset.",
)
INSPECT = ToolDefinition(
    "tau.inspect",
    RESERVATION_ID,
    FACTS,
    contract("result.reservation_id == args.reservation_id", RESERVATION_ID, FACTS),
    Effects(("booking_facts",), ()),
    "Read itinerary and passenger facts unaffected by cancellation.",
)
ELIGIBLE = ToolDefinition(
    "tau.eligibility",
    RESERVATION_ID,
    ELIGIBILITY,
    contract(
        "result.reservation_id == args.reservation_id and result.eligible == "
        "(result.active and result.no_flown and (result.within_24h or result.airline_cancelled "
        "or result.business or result.covered_reason))",
        RESERVATION_ID,
        ELIGIBILITY,
    ),
    Effects(("reservation_state",), ()),
    "Check current cancellation eligibility. The fixed user briefs supply no covered insurance reason.",
)
CONFIRM = ToolDefinition(
    "tau.confirm",
    RESERVATION_ID,
    CONFIRMATION,
    contract("result.reservation_id == args.reservation_id", RESERVATION_ID, CONFIRMATION),
    Effects(("reservation_state",), ()),
    "Present actual cancellation details to the benchmark's fixed confirmation fixture.",
)
CANCEL = ToolDefinition(
    "tau.cancel",
    RESERVATION_ID,
    B,
    contract("result", RESERVATION_ID, B),
    Effects(("reservation_state",), ("reservation_state",)),
    "Invoke the original cancellation tool; requires a fresh eligible record and explicit confirmation.",
)


class AirlineCatalog:
    namespace, version, types = "tau.tools", "1", ()
    tools = (PROFILE_TOOL, INSPECT, ELIGIBLE, CONFIRM, CANCEL)
