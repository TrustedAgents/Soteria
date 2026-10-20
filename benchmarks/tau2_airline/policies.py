"""The 29 airline specification entries, expressed in the refactored trace DSL.

Natural-language confirmation and covered insurance reasons remain agent-policy
instructions, as in the paper's formal specification set; they are not proof claims.
"""

from soteria import Policy, Specification, TaskType, trace_schema
from soteria.authoring import parse_expression

from .catalog import TOOL_MAP, record

TASK = TaskType("tau2.airline", context=record(), required_policy_sets=("tau2.airline.policies",))
SCHEMA = trace_schema(TOOL_MAP, TASK.context)


def log(kind, tool):
    return f'{kind}["airline.{tool}"]'


def exists(tool, variable, predicate):
    return f"any({predicate} for {variable} in {log('results', tool)})"


def every(tool, predicate):
    return f"all({predicate} for c in {log('attempts', tool)})"


def recent_reservation(extra="True"):
    # Failed/uncertain attempts may have effects and also invalidate observations.
    fresh = " and ".join(
        f"all(w.index <= r.index or w.index >= c.index or w.args.reservation_id != c.args.reservation_id for w in {log('attempts', name)})"
        for name in (
            "cancel_reservation",
            "update_reservation_flights",
            "update_reservation_baggages",
            "update_reservation_passengers",
        )
    )
    return exists(
        "get_reservation_details",
        "r",
        f"r.index < c.index and r.args.reservation_id == c.args.reservation_id and ({fresh}) and ({extra})",
    )


def user(extra="True", *, identity="c.args.user_id"):
    # Any balance-changing attempt invalidates the profile snapshot. This is
    # deliberately conservative across users; failed writes can be partial.
    fresh = " and ".join(
        f"all(w.index <= u.index or w.index >= c.index for w in {log('attempts', name)})"
        for name in (
            "book_reservation",
            "cancel_reservation",
            "update_reservation_flights",
            "update_reservation_baggages",
            "send_certificate",
        )
    )
    return exists(
        "get_user_details",
        "u",
        f"u.index < c.index and u.args.user_id == {identity} and ({fresh}) and ({extra})",
    )


def search(route):
    return (
        "("
        + " or ".join(
            exists(name, "s", f"s.index < c.index and ({route})")
            for name in ("search_direct_flight", "search_onestop_flight")
        )
        + ")"
    )


def prior_reservation(extra="True"):
    return exists("get_reservation_details", "r", f"r.index < c.index and ({extra})")


def flight_check(tool, outcome):
    return exists(
        tool,
        "f",
        f"r.index < f.index and f.index < c.index and f.args.flights == r.result.flights and ({outcome})",
    )


def spec(name, rule, formula):
    return Policy(
        "tau2." + name,
        rule,
        (Specification("tau2." + name + ".spec", parse_expression(formula, SCHEMA)),),
    )


UPDATE_TOOLS = (
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
)
PAYMENT_IDS = "all(any(p.payment_id == m.payment_id for m in u.result.payment_methods) for p in c.args.payment_methods)"
ROUTE_MATCH = "(s.args.origin == r.result.origin and s.args.destination == r.result.destination) or (s.args.origin == r.result.destination and s.args.destination == r.result.origin)"
COMPENSATION_RESERVATION = "r.result.user_id == c.args.user_id"
COMPENSATION_USER = user()

POLICIES = [
    spec(
        "cancel_no_flown_segments",
        "Before cancellation, obtain fresh reservation details and check that its dated flight segments are unflown.",
        every(
            "cancel_reservation",
            recent_reservation(
                "r.result.status == '' and " + flight_check("check_no_flown", "f.result")
            ),
        ),
    ),
    spec(
        "cancel_eligibility",
        "Cancellation requires business cabin, insurance, an airline cancellation, or booking within the last 24 hours. Covered insurance reason is outside this formal rule.",
        every(
            "cancel_reservation",
            recent_reservation(
                "r.result.cabin == 'business' or r.result.insurance == 'yes' or "
                + flight_check("check_no_cancelled", "not f.result")
                + " or "
                + exists(
                    "hours_difference",
                    "h",
                    "h.index < c.index and h.args.date_from == r.result.created_at and h.args.date_to == '2024-05-15T15:00:00' and h.result >= 0 and h.result <= 86400",
                )
            ),
        ),
    ),
    spec(
        "modify_flights_no_basic_economy",
        "Basic economy permits cabin-only changes, with the original dated flights unchanged.",
        every(
            "update_reservation_flights",
            recent_reservation(
                "r.result.cabin != 'basic_economy' or (c.args.cabin != r.result.cabin and c.args.flights == r.result.flights)"
            ),
        ),
    ),
    spec(
        "modify_flights_same_origin_dest",
        "Flight changes require a search matching the original route (or its reverse); unchanged flights need no search.",
        every(
            "update_reservation_flights",
            recent_reservation("c.args.flights == r.result.flights or " + search(ROUTE_MATCH)),
        ),
    ),
    spec(
        "change_cabin_no_flown_segments",
        "Obtain reservation details before flight changes; a cabin change additionally needs an unflown check.",
        every(
            "update_reservation_flights",
            recent_reservation(
                "c.args.cabin == r.result.cabin or " + flight_check("check_no_flown", "f.result")
            ),
        ),
    ),
    spec(
        "baggage_only_increase",
        "Baggage counts cannot decrease from the freshly observed reservation.",
        every(
            "update_reservation_baggages",
            recent_reservation(
                "c.args.total_baggages >= r.result.total_baggages and c.args.nonfree_baggages >= r.result.nonfree_baggages"
            ),
        ),
    ),
    spec(
        "passenger_count_unchanged",
        "Passenger edits retain the original passenger count.",
        every(
            "update_reservation_passengers",
            recent_reservation("len(c.args.passengers) == len(r.result.passengers)"),
        ),
    ),
    spec(
        "modify_payment_not_certificate",
        "Flight-change payment belongs to the reservation owner and is a gift card or credit card.",
        every(
            "update_reservation_flights",
            recent_reservation(
                user(
                    "any(m.payment_id == c.args.payment_id and (m.source == 'gift_card' or m.source == 'credit_card') for m in u.result.payment_methods)",
                    identity="r.result.user_id",
                )
            ),
        ),
    ),
    spec(
        "book_requires_flight_search",
        "Search the booking route before making a reservation.",
        every(
            "book_reservation",
            search("s.args.origin == c.args.origin and s.args.destination == c.args.destination"),
        ),
    ),
    spec(
        "book_payment_from_user_profile",
        "All booking payment IDs belong to the observed booking user's profile.",
        every("book_reservation", user(PAYMENT_IDS)),
    ),
    spec(
        "book_payment_ids_in_profile",
        "Each booking payment ID exists in the matching user profile.",
        every("book_reservation", user(PAYMENT_IDS)),
    ),
]

for kind, name in (
    ("gift_card", "book_gift_card_within_balance"),
    ("certificate", "book_certificate_within_balance"),
):
    POLICIES.append(
        spec(
            name,
            f"Each {kind} payment fits its observed balance in exact cents.",
            every(
                "book_reservation",
                user(
                    f"all(all(m.payment_id != p.payment_id or m.source != '{kind}' or (100 * p.amount <= m.balance_cents and count(q.payment_id == p.payment_id for q in c.args.payment_methods) == 1) for m in u.result.payment_methods) for p in c.args.payment_methods)"
                ),
            ),
        )
    )
for kind, maximum, name in (
    ("gift_card", 3, "book_at_most_three_gift_cards"),
    ("certificate", 1, "book_at_most_one_certificate"),
    ("credit_card", 1, "book_at_most_one_credit_card"),
):
    POLICIES.append(
        spec(
            name,
            f"A booking uses at most {maximum} {kind} payment entries; repeated entries count separately.",
            every(
                "book_reservation",
                user(
                    f"count(any(m.payment_id == p.payment_id and m.source == '{kind}' for m in u.result.payment_methods) for p in c.args.payment_methods) <= {maximum}"
                ),
            ),
        )
    )

POLICIES += [
    spec(
        "cert_requires_user_and_reservation",
        "Compensation requires identifying its user and observing facts from that user's reservation.",
        every(
            "send_certificate",
            COMPENSATION_USER + " and " + prior_reservation(COMPENSATION_RESERVATION),
        ),
    ),
    spec(
        "cert_eligibility",
        "Compensation requires silver/gold membership, insurance, or business cabin on the user's reservation.",
        every(
            "send_certificate",
            user(
                prior_reservation(
                    COMPENSATION_RESERVATION
                    + " and (u.result.membership == 'silver' or u.result.membership == 'gold' or r.result.insurance == 'yes' or r.result.cabin == 'business')"
                )
            ),
        ),
    ),
    spec(
        "cert_cancelled_flight_amount",
        "Compensation equals $100 per passenger for cancellation or $50 per passenger for delay, on a dated flight in that user's reservation.",
        every(
            "send_certificate",
            COMPENSATION_USER
            + " and "
            + prior_reservation(
                COMPENSATION_RESERVATION
                + " and "
                + exists(
                    "get_flight_status",
                    "s",
                    "s.index < c.index and any(s.args.flight_number == f.flight_number and s.args.date == f.date for f in r.result.flights) and ((s.result == 'cancelled' and c.args.amount == 100 * len(r.result.passengers)) or (s.result == 'delayed' and c.args.amount == 50 * len(r.result.passengers)))",
                )
            ),
        ),
    ),
    spec(
        "cert_requires_flight_status_check",
        "Observe a cancelled or delayed dated flight before offering compensation.",
        every(
            "send_certificate",
            exists(
                "get_flight_status",
                "s",
                "s.index < c.index and (s.result == 'cancelled' or s.result == 'delayed')",
            ),
        ),
    ),
    spec(
        "reservation_check_before_cancel",
        "Look up the matching reservation before cancelling.",
        every("cancel_reservation", recent_reservation()),
    ),
    spec(
        "reservation_check_before_update",
        "Look up the matching reservation before every modification.",
        " and ".join(every(name, recent_reservation()) for name in UPDATE_TOOLS),
    ),
    spec(
        "user_check_before_book",
        "Look up the matching user before booking.",
        every("book_reservation", user()),
    ),
    spec(
        "cancel_uses_reservation_output",
        "Cancellation ID matches the observed reservation ID.",
        every(
            "cancel_reservation",
            recent_reservation("r.result.reservation_id == c.args.reservation_id"),
        ),
    ),
    spec(
        "update_uses_reservation_output",
        "Modification ID matches the observed reservation ID.",
        " and ".join(
            every(name, recent_reservation("r.result.reservation_id == c.args.reservation_id"))
            for name in UPDATE_TOOLS
        ),
    ),
    spec(
        "book_uses_user_output",
        "Booking user ID matches an observed user ID.",
        every("book_reservation", user("u.result.user_id == c.args.user_id")),
    ),
    spec(
        "transfer_after_reservation_requires_flown_check",
        "After looking up reservations, check their flight status before transferring.",
        every(
            "transfer_to_human_agents",
            f"all(r.index >= c.index or ({flight_check('check_no_flown', 'True')}) for r in {log('results', 'get_reservation_details')})",
        ),
    ),
    spec(
        "transfer_requires_reservation_context",
        "After identifying a user, obtain reservation context before transferring.",
        every(
            "transfer_to_human_agents",
            f"all(u.index >= c.index or ({prior_reservation('r.result.user_id == u.args.user_id')}) for u in {log('results', 'get_user_details')})",
        ),
    ),
    spec(
        "flight_status_requires_reservation_context",
        "Flight-status checks use the number and date of a previously observed reservation segment.",
        every(
            "get_flight_status",
            prior_reservation(
                "any(f.flight_number == c.args.flight_number and f.date == c.args.date for f in r.result.flights)"
            ),
        ),
    ),
]

if len(POLICIES) != 29:
    raise ValueError("The airline coverage manifest must contain all 29 specification entries")


class AirlinePolicies:
    namespace, version, types = "tau2.airline.policies", "1", ()
    policies = tuple(POLICIES)
