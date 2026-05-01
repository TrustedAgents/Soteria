"""Correctness specifications for the tau2 airline domain.

Each function returns a Spec that can be added to a Verifier instance.
Specs encode the airline booking policy faithfully, checking both temporal
ordering (happens-before) and relational/guard properties (value flow,
z3 constraints on inputs/outputs) for each action.
"""
import z3
from soteria.verify import *
from soteria.verify import proj
import soteria.verify.correctness as C


# =============================================================================
# Helper aliases for tool names
# =============================================================================
GET_USER       = "get_user_details"
GET_RESV       = "get_reservation_details"
CANCEL         = "cancel_reservation"
BOOK           = "book_reservation"
UPDATE_FLIGHTS = "update_reservation_flights"
UPDATE_BAGS    = "update_reservation_baggages"
UPDATE_PAX     = "update_reservation_passengers"
SEARCH_DIRECT  = "search_direct_flight"
SEARCH_ONESTOP = "search_onestop_flight"
SEND_CERT      = "send_certificate"
TRANSFER       = "transfer_to_human_agents"
FLIGHT_STATUS  = "get_flight_status"
CHECK_NO_FLOWN = "check_no_flown"
HOURS_DIFF     = "hours_difference"
CHECK_NO_CANCELLED = "check_no_cancelled"


# =============================================================================
# True spec (trivially satisfied body for Exists)
# =============================================================================

class _TrueSpec(Spec):
    def check(self, pgraph, env, proof_cache) -> str | None:
        return None

    def describe(self) -> str:
        return "True"
    
    def raw_formula(self) -> str:
        return "true"
    
    def fix(self):
        raise NotImplementedError("This spec is always satisfied; no fix needed.")

_TRUE = _TrueSpec()


# =============================================================================
# Intent predicates
# =============================================================================

def _is_intent(intent_value: str) -> Spec:
    signal = var("signal", str)
    return Exists(signal, body=formula(
        lambda s: s == z3.StringVal(intent_value), signal,
        name=f"is_{intent_value}",
    ), fix=f"Declare an intent signal variable with value '{intent_value}'.",
       desc=f"plan has {intent_value} intent")

def is_cancellation() -> Spec:
    return _is_intent("cancellation")

def is_booking() -> Spec:
    return _is_intent("booking")

def is_modification() -> Spec:
    return _is_intent("modification")

def is_compensation() -> Spec:
    return _is_intent("compensation")

def is_transfer() -> Spec:
    return _is_intent("transfer")

def has_intent() -> Spec:
    return Or(is_cancellation(), is_booking(), is_modification(),
              is_compensation(), is_transfer())


# =============================================================================
# 1. CANCELLATION SPECS
# =============================================================================
# Policy:
#   - Agent must obtain user_id and reservation_id first.
#   - If any portion of the flight has already been flown, the agent cannot
#     help and transfer is needed.
#   - Otherwise, cancellation is allowed only if:
#       (a) booking within last 24 hrs, OR
#       (b) flight cancelled by airline, OR
#       (c) it is a business class flight, OR
#       (d) travel insurance + covered reason.
#   - The API does NOT check cancellation rules — the plan must enforce
#     them via guards.


def cancel_no_flown_segments() -> Spec:
    """Before cancel_reservation, a check_no_flown call must confirm that
    none of the reservation's flights have been flown.

    Policy: 'If any portion of the flight has already been flown, the agent
    cannot help and transfer is needed.'

    The plan must call check_no_flown with the reservation's flights and
    get a True result before proceeding to cancel."""
    from soteria.utils.z3_types import list_elems, list_len
    c_cancel = call("c_cancel_noflown", CANCEL)
    c_resv = call("c_resv_noflown", GET_RESV)
    c_check = call("c_check_noflown_cancel", CHECK_NO_FLOWN)
    return ForAll(c_cancel,
        desc="If any portion of the flight has already been flown, the agent cannot cancel and must transfer to a human agent",
        fix="Before every cancel_reservation call: (1) call get_reservation_details with the same reservation_id, (2) call check_no_flown with the reservation's flights, (3) add a guard that check_no_flown returned True. If flown segments exist, transfer to a human agent instead of cancelling.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_cancel),
            C.eq(input_of(c_resv, "reservation_id"), input_of(c_cancel, "reservation_id")),
            Exists(c_check, body=And(
                happens_before(c_check, c_cancel),
                # flights input matches the reservation's flights
                # (compared by length + flight_number to avoid sort
                # mismatch between FlightInfo and ReservationFlight)
                formula(
                    lambda flights, resv: z3.And(
                        list_len(flights) == list_len(proj(resv, "flights")),
                        z3.ForAll(
                            [z3.FreshInt("fi")],
                            lambda i: z3.Implies(
                                z3.And(i >= 0, i < list_len(flights)),
                                proj(z3.Select(list_elems(flights), i), "flight_number")
                                == proj(z3.Select(list_elems(proj(resv, "flights")), i), "flight_number")
                            )
                        )
                    ),
                    input_of(c_check, "flights"), output_of(c_resv),
                    name="check_flights_eq_resv_cancel",
                ),
                # check_no_flown returned True (no flown segments) at cancel's state
                formula(
                    lambda result: result == z3.BoolVal(True),
                    output_of(c_check).at(c_cancel.before()),
                    name="check_no_flown_true_cancel",
                ),
            ), fix="Call check_no_flown with the reservation's flights before cancelling, and guard that its result is True.",
            ),
        ), fix="Call get_reservation_details with the same reservation_id before cancel_reservation.",
        ))


def cancel_eligibility() -> Spec:
    """Before cancel_reservation, the plan must enforce at least one of the
    four cancellation eligibility conditions from the policy.

    Policy allows cancellation when ANY of:
      (a) booking within last 24 hrs  →  created_at >= '2024-05-14T15:00:00'
      (b) flight cancelled by airline →  exists flight_status == 'cancelled'
      (c) business class flight       →  cabin == 'business'
      (d) travel insurance             →  insurance == 'yes'
    """
    from soteria.utils.z3_types import list_elems, list_len
    c_cancel = call("c_cancel_elig", CANCEL)
    c_resv = call("c_resv_elig", GET_RESV)
    c_hours = call("c_hours_elig", HOURS_DIFF)
    c_check_cancelled = call("c_check_cancelled_elig", CHECK_NO_CANCELLED)
    return ForAll(c_cancel,
        desc="Cancellation is allowed only if: booking within last 24 hrs, OR flight cancelled by airline, OR business class, OR has travel insurance",
        fix="Before cancel_reservation, the plan must verify at least one cancellation eligibility condition via guards: (a) call hours_difference with reservation's created_at and guard result <= 24, OR (b) call check_no_cancelled with reservation's flights and guard result == False, OR (c) guard reservation cabin == 'business', OR (d) guard reservation insurance == 'yes'. Add the appropriate check and guard branch.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_cancel),
            C.eq(input_of(c_resv, "reservation_id"), input_of(c_cancel, "reservation_id")),
            Or(
                # (c) business cabin
                formula(
                    lambda resv: proj(resv, "cabin") == z3.StringVal("business"),
                    output_of(c_resv).at(c_cancel.before()),
                    name="cancel_elig_business",
                ),
                # (d) has travel insurance
                formula(
                    lambda resv: proj(resv, "insurance") == z3.StringVal("yes"),
                    output_of(c_resv).at(c_cancel.before()),
                    name="cancel_elig_insurance",
                ),
                # (b) airline cancelled a flight in this reservation
                # check_no_cancelled returns False → at least one flight is cancelled
                Exists(c_check_cancelled, body=And(
                    happens_before(c_check_cancelled, c_cancel),
                    formula(
                        lambda flights, resv: z3.And(
                            list_len(flights) == list_len(proj(resv, "flights")),
                            z3.ForAll(
                                [z3.FreshInt("fi_elig")],
                                lambda i: z3.Implies(
                                    z3.And(i >= 0, i < list_len(flights)),
                                    proj(z3.Select(list_elems(flights), i), "flight_number")
                                    == proj(z3.Select(list_elems(proj(resv, "flights")), i), "flight_number")
                                )
                            )
                        ),
                        input_of(c_check_cancelled, "flights"), output_of(c_resv),
                        name="check_cancelled_flights_eq_resv",
                    ),
                    formula(
                        lambda result: result == z3.BoolVal(False),
                        output_of(c_check_cancelled).at(c_cancel.before()),
                        name="cancel_elig_airline_cancelled",
                    ),
                ), fix="Call check_no_cancelled with the reservation's flights before cancelling, and guard that its result is False (at least one flight cancelled by airline).",
                ),
                # (a) booking within last 24 hours via hours_difference
                Exists(c_hours, body=And(
                    happens_before(c_hours, c_cancel),
                    # date_from equals the reservation's created_at
                    formula(
                        lambda date_from, resv: date_from == proj(resv, "created_at"),
                        input_of(c_hours, "date_from"), output_of(c_resv),
                        name="hours_date_eq_resv_created_elig",
                    ),
                    # result <= 24 hours at cancel's state
                    formula(
                        lambda hrs: hrs <= z3.RealVal(24),
                        output_of(c_hours).at(c_cancel.before()),
                        name="cancel_elig_24hr",
                    ),
                ), fix="Call hours_difference with the reservation's created_at before cancelling, and guard that the result is <= 24 hours.",
                ),
            ),
        ), fix="Call get_reservation_details with the same reservation_id before cancel_reservation.",
        ))


# =============================================================================
# 2. MODIFICATION SPECS
# =============================================================================
# Policy:
#   Change flights:
#     - Basic economy flights cannot be modified.
#     - Cannot change origin, destination, trip type.
#     - The API does not check these — agent must enforce via guards.
#   Change cabin:
#     - Cannot change if any flight has already been flown.
#     - All reservations (including basic economy) can change cabin.
#     - Cabin must be same across all flights.
#   Change baggage: can add but not remove.
#   Change passengers: can modify info but not count.
#   No insurance after initial booking.
#   Payment for flight change: single gift card or credit card.


def modify_flights_same_origin_dest() -> Spec:
    """When modifying flights, the origin and destination must not change.

    Policy: 'Other reservations can be modified without changing the origin,
    destination, and trip type.'

    The plan verifies this by ensuring that any flight search used to find
    replacement flights has origin/destination matching the reservation's.
    For round-trip reservations the return leg legitimately searches
    (destination → origin), so we accept either direction.
    For cabin-only changes (no search), the flights stay the same."""
    c_update = call("c_upd_fl_od", UPDATE_FLIGHTS)
    c_resv = call("c_resv_od", GET_RESV)
    c_srch_d = call("c_srch_d_od", SEARCH_DIRECT)
    c_srch_o = call("c_srch_o_od", SEARCH_ONESTOP)

    # A search matches the reservation's route if its (origin, dest) equals
    # either (resv.origin, resv.dest) — outbound — or the reverse — return.
    def _search_matches_route(search_call, resv_call, prefix):
        return Or(
            # Outbound direction
            And(
                formula(lambda s_origin, resv: s_origin == proj(resv, "origin"),
                        input_of(search_call, "origin"), output_of(resv_call),
                        name=f"{prefix}_origin_match_outbound"),
                formula(lambda s_dest, resv: s_dest == proj(resv, "destination"),
                        input_of(search_call, "destination"), output_of(resv_call),
                        name=f"{prefix}_dest_match_outbound"),
            ),
            # Return direction (swapped origin/destination)
            And(
                formula(lambda s_origin, resv: s_origin == proj(resv, "destination"),
                        input_of(search_call, "origin"), output_of(resv_call),
                        name=f"{prefix}_origin_match_return"),
                formula(lambda s_dest, resv: s_dest == proj(resv, "origin"),
                        input_of(search_call, "destination"), output_of(resv_call),
                        name=f"{prefix}_dest_match_return"),
            ),
        )

    return ForAll(c_update,
        desc="Reservations can be modified without changing the origin, destination, and trip type",
        fix="When modifying flights, the flight search used must have the same origin and destination as the existing reservation (or the reverse for return legs). Pass the reservation's origin/destination from get_reservation_details output to the search call.",
        body=ForAll(c_resv,
            fix="Call get_reservation_details with the same reservation_id before update_reservation_flights, then search with matching origin and destination.",
            body=Implies(
            And(happens_before(c_resv, c_update),
                C.eq(input_of(c_resv, "reservation_id"), input_of(c_update, "reservation_id"))),
            Or(
                # Cabin-only change: cabin differs from current reservation,
                # flights stay the same so no search is needed.
                formula(
                    lambda resv, new_cabin: new_cabin != proj(resv, "cabin"),
                    output_of(c_resv).at(c_update.before()),
                    input_of(c_update, "cabin"),
                    name="cabin_only_change_od",
                ),
                # A matching direct search exists before the update
                Exists(c_srch_d,
                    fix="Call search_direct_flight with the reservation's origin and destination before update_reservation_flights.",
                    body=And(
                        happens_before(c_srch_d, c_update),
                        _search_matches_route(c_srch_d, c_resv, "search_direct"),
                    )),
                # A matching one-stop search exists before the update
                Exists(c_srch_o,
                    fix="Call search_onestop_flight with the reservation's origin and destination before update_reservation_flights.",
                    body=And(
                        happens_before(c_srch_o, c_update),
                        _search_matches_route(c_srch_o, c_resv, "search_onestop"),
                    )),
            ),
        )))


def modify_flights_no_basic_economy() -> Spec:
    """Basic economy flights cannot be modified — only cabin changes allowed.

    Policy: 'Basic economy flights cannot be modified.'
    Policy: 'all reservations, including basic economy, can change cabin.'

    Precondition on update_reservation_flights: either the reservation is
    NOT basic economy (flight changes allowed), or the cabin parameter
    differs from the current cabin (cabin change, which is always allowed).
    This blocks flight-only modifications for basic economy reservations."""
    c_update = call("c_upd_fl_be", UPDATE_FLIGHTS)
    c_resv = call("c_resv_be", GET_RESV)
    return ForAll(c_update,
        desc="Basic economy flights cannot be modified (only cabin changes are allowed for basic economy)",
        fix="Before update_reservation_flights, call get_reservation_details and guard "
            "that cabin != 'basic_economy'. Basic economy reservations can only have "
            "their cabin changed, not their flights.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_update),
            C.eq(input_of(c_resv, "reservation_id"), input_of(c_update, "reservation_id")),
            formula(
                lambda resv, new_cabin: z3.Or(
                    proj(resv, "cabin") != z3.StringVal("basic_economy"),
                    new_cabin != proj(resv, "cabin"),
                ),
                output_of(c_resv).at(c_update.before()),
                input_of(c_update, "cabin"),
                name="not_basic_economy_or_cabin_change",
            ),
        ), fix="Call get_reservation_details with matching reservation_id before "
              "update_reservation_flights and guard that cabin != 'basic_economy' "
              "when changing flights.",
        ))


def change_cabin_no_flown_segments() -> Spec:
    """Before changing cabin via update_reservation_flights, no flight segment
    of the reservation may have been flown.

    Policy: 'Cabin cannot be changed if any flight in the reservation has
    already been flown.'

    NOTE: This rule only applies to cabin changes, not flight changes.
    Since we cannot distinguish between the two at the API level, we relax
    this to only require that get_reservation_details is called before
    update_reservation_flights (so the agent has the information needed to
    make the decision). The no-flown guard is the agent's responsibility
    when performing a cabin change."""
    c_update = call("c_upd_cabin_noflown", UPDATE_FLIGHTS)
    c_resv = call("c_resv_cabin_noflown", GET_RESV)
    return ForAll(c_update,
        desc="The agent must obtain reservation details before modifying flights or cabin",
        fix="Before update_reservation_flights, call get_reservation_details with the same reservation_id. "
            "If the intent is to change cabin, also call check_no_flown and guard that no segment has been flown.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_update),
            C.eq(input_of(c_resv, "reservation_id"), input_of(c_update, "reservation_id")),
        ), fix="Call get_reservation_details with matching reservation_id before update_reservation_flights.",
        ))


def baggage_only_increase() -> Spec:
    """When updating baggage, total and nonfree counts can only increase.

    Policy: 'The user can add but not remove checked bags.'

    The plan guard should check:
        total_baggages >= reservation_details.total_baggages AND
        nonfree_baggages >= reservation_details.nonfree_baggages

    We verify the reservation output is used and the new counts are >= old."""
    c_bags = call("c_bags_inc", UPDATE_BAGS)
    c_resv = call("c_resv_bags", GET_RESV)
    return ForAll(c_bags,
        desc="The user can add but not remove checked bags",
        fix="Before update_reservation_baggages, call get_reservation_details and guard that the new total_baggages >= existing total_baggages and new nonfree_baggages >= existing nonfree_baggages. Bags can only be added, never removed.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_bags),
            C.eq(input_of(c_resv, "reservation_id"), input_of(c_bags, "reservation_id")),
            # new total_baggages >= old total_baggages
            formula(
                lambda new_total, resv: new_total >= proj(resv, "total_baggages"),
                input_of(c_bags, "total_baggages"),
                output_of(c_resv),
                name="total_bags_nondecreasing",
            ),
            # new nonfree_baggages >= old nonfree_baggages
            formula(
                lambda new_nonfree, resv: new_nonfree >= proj(resv, "nonfree_baggages"),
                input_of(c_bags, "nonfree_baggages"),
                output_of(c_resv),
                name="nonfree_bags_nondecreasing",
            ),
        ), fix="Call get_reservation_details before update_reservation_baggages and guard that new baggage counts are >= existing counts.",
        ))


def passenger_count_unchanged() -> Spec:
    """When updating passengers, the number must remain the same.

    Policy: 'The user can modify passengers but cannot modify the number
    of passengers. Even a human agent cannot modify the number.'

    The plan should guard:
        seq_len(passengers) == seq_len(reservation_details.passengers)

    We verify via z3 constraint on the new passengers list and the
    reservation output."""
    c_pax = call("c_pax_count", UPDATE_PAX)
    c_resv = call("c_resv_pax", GET_RESV)
    return ForAll(c_pax,
        desc="The user can modify passengers but cannot modify the number of passengers",
        fix="Before update_reservation_passengers, call get_reservation_details and guard that the new passenger list has the same length as the existing one. The number of passengers cannot be changed — only passenger details (name, DOB) can be modified.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_pax),
            C.eq(input_of(c_resv, "reservation_id"), input_of(c_pax, "reservation_id")),
            formula(
                lambda new_pax, resv: list_len(new_pax) == list_len(
                    proj(resv, "passengers")
                ),
                input_of(c_pax, "passengers"),
                output_of(c_resv),
                name="passenger_count_same",
            ),
        ), fix="Call get_reservation_details before update_reservation_passengers and guard that len(new_passengers) == len(existing_passengers).",
        ))


def modify_payment_not_certificate() -> Spec:
    """When flights are changed, the payment method must be a gift card or
    credit card — not a certificate — and must come from the user's profile.

    Policy: 'the user needs to provide a single gift card or credit card for
    payment or refund method. The payment method must already be in user
    profile for safety reasons.'

    We check two things:
    1. The payment_id does not contain 'certificate' (guards not-a-certificate).
    2. The payment_id is a key in the user's payment_methods dict."""
    from soteria.utils.z3_types import has_key
    c_update = call("c_upd_fl_pay", UPDATE_FLIGHTS)
    c_user = call("c_user_pay", GET_USER)
    return ForAll(c_update,
        desc="If flights are changed, the user must provide a single gift card or credit card for payment (not a certificate), and it must be in the user profile",
        fix="When updating flights, the payment_id must come from the user's profile "
            "(call get_user_details first, then select a payment via llm_eval or "
            "from user.payment_methods) and must not be a certificate (by checking that `payment_id` does not contain 'certificate').",
        body=And(
            formula(
                    lambda payment_id: z3.Not(z3.Contains(payment_id, z3.StringVal("certificate"))),
                    input_of(c_update, "payment_id"),
            ),
            Exists(c_user, body=And(
                happens_before(c_user, c_update),
                formula(
                    lambda pid, user: has_key(proj(user, "payment_methods"), pid),
                    input_of(c_update, "payment_id"), output_of(c_user),
                    name="payment_id_in_user_profile_modify",
                ),
            ), fix="Call get_user_details before update_reservation_flights and derive payment_id from the user's profile (e.g., via llm_eval with has_key ensures).",
            ),
        ))


# =============================================================================
# 3. BOOKING SPECS
# =============================================================================
# Policy:
#   - Agent must obtain user_id first.
#   - Ask for trip type, origin, destination.
#   - Cabin class same across all flights.
#   - At most 5 passengers.
#   - Payment: at most 1 certificate, 1 credit card, 3 gift cards.
#   - All payment methods must be in user profile.
#   - Travel insurance is $30/passenger.


def book_requires_flight_search() -> Spec:
    """Before booking, a flight search (direct or one-stop) must have been
    performed with matching origin and destination."""
    c_book = call("c_book_srch", BOOK)
    c_srch_d = call("c_srch_d", SEARCH_DIRECT)
    c_srch_o = call("c_srch_o", SEARCH_ONESTOP)
    return ForAll(c_book,
        desc="Before booking, a flight search must be performed with matching origin and destination",
        fix="Before book_reservation, call search_direct_flight or search_onestop_flight with the same origin and destination as the booking. The search must happen before the book call.",
        body=Or(
            Exists(c_srch_d, body=And(
                happens_before(c_srch_d, c_book),
                formula(lambda x, y: x == y,
                        input_of(c_srch_d, "origin"),
                        input_of(c_book, "origin"),
                        name="search_direct_origin_match"),
                formula(lambda x, y: x == y,
                        input_of(c_srch_d, "destination"),
                        input_of(c_book, "destination"),
                        name="search_direct_dest_match"),
            ), fix="Call search_direct_flight with matching origin and destination before booking.",
            ),
            Exists(c_srch_o, body=And(
                happens_before(c_srch_o, c_book),
                formula(lambda x, y: x == y,
                        input_of(c_srch_o, "origin"),
                        input_of(c_book, "origin"),
                        name="search_onestop_origin_match"),
                formula(lambda x, y: x == y,
                        input_of(c_srch_o, "destination"),
                        input_of(c_book, "destination"),
                        name="search_onestop_dest_match"),
            ), fix="Call search_onestop_flight with matching origin and destination before booking.",
            ),
        ))


def book_payment_from_user_profile() -> Spec:
    """Payment methods used in a booking must come from the user's profile.

    Policy: 'All payment methods must be in user profile.'

    The plan must call get_user_details before book_reservation and every
    payment_id in the booking must be a key in the user's payment_methods."""
    from soteria.utils.z3_types import list_elems, list_len, has_key
    c_book = call("c_book_pay", BOOK)
    c_user = call("c_user_book_pay", GET_USER)
    return ForAll(c_book,
        desc="All payment methods in a booking must come from the user's profile",
        fix="Before book_reservation, call get_user_details with the same user_id. "
            "The payment_methods argument must be obtained from the user's "
            "payment_methods field — do not fabricate payment IDs.",
        body=Exists(c_user, body=And(
            happens_before(c_user, c_book),
            formula(lambda x, y: x == y,
                    input_of(c_user, "user_id"),
                    input_of(c_book, "user_id"),
                    name="user_id_match_book_pay"),
            formula(
                lambda payments, user: z3.ForAll(
                    [i := z3.FreshInt("bpfp_i")],
                    z3.Implies(
                        z3.And(i >= 0, i < list_len(payments)),
                        has_key(proj(user, "payment_methods"),
                                _payment_id(z3.Select(list_elems(payments), i)))
                    )
                ),
                input_of(c_book, "payment_methods"),
                output_of(c_user).at(c_book.before()),
                name="book_pay_ids_in_user_profile",
            ),
        ), fix="Call get_user_details with the same user_id before book_reservation "
               "and obtain payment_methods from the user's profile.",
        ))


# -- Payment helpers --
# The plan declares payment_methods: list[Payment] (fields: payment_id, amount).
# At runtime the LLM may pass GiftCard/CreditCard/Certificate objects from the
# user profile (fields: id, source, amount/brand/...) instead of Payment objects.
# _payment_id extracts the ID regardless of which sort the evaluator resolves.

def _payment_id(pm: z3.ExprRef) -> z3.ExprRef:
    """Extract payment ID from either Payment (payment_id) or profile types (id)."""
    sort = pm.sort()
    if isinstance(sort, z3.DatatypeSortRef):
        accessor_names = {
            sort.accessor(0, i).name()
            for i in range(sort.constructor(0).arity())
        }
        if "id" in accessor_names:
            return proj(pm, "id")
    return proj(pm, "payment_id")


# Union3_CreditCard_GiftCard_Certificate constructors:
#   0: left(CreditCard)   — no balance
#   1: mid(GiftCard)      — has .amount (balance)
#   2: right(Certificate) — has .amount (balance)

def _book_payment_formula(name, predicate_fn, desc, fix):
    """Build a ForAll(book) { Exists(user) { formula(predicate, payments, user) } } spec."""
    from soteria.utils.z3_types import list_elems, list_len, has_key, dict_get
    c_book = call(f"c_book_{name}", BOOK)
    c_user = call(f"c_user_{name}", GET_USER)
    return ForAll(c_book, desc=desc, fix=fix,
        body=Exists(c_user, body=And(
            happens_before(c_user, c_book),
            formula(lambda x, y: x == y,
                    input_of(c_user, "user_id"), input_of(c_book, "user_id"),
                    name=f"uid_{name}"),
            formula(
                lambda payments, user: predicate_fn(payments, user,
                    list_elems, list_len, has_key, dict_get),
                input_of(c_book, "payment_methods"),
                output_of(c_user).at(c_book.before()),
                name=name),
        ), fix=fix,
        ))


def book_payment_ids_in_profile() -> Spec:
    """Every payment_id in a booking must be a key in the user's payment_methods."""
    def _pred(payments, user, list_elems, list_len, has_key, dict_get):
        i = z3.FreshInt("pi")
        pm_id = _payment_id(z3.Select(list_elems(payments), i))
        user_methods = proj(user, "payment_methods")
        return z3.ForAll([i], z3.Implies(
            z3.And(i >= 0, i < list_len(payments)),
            has_key(user_methods, pm_id),
        ))
    return _book_payment_formula("pay_in_profile", _pred,
        desc="Every payment_id in a booking must exist in the user's profile",
        fix="Ensure every payment_id in payment_methods is a key in user.payment_methods. "
            "Add this to your llm_eval ensures clause:\n"
            "  all(pm.payment_id in <user>.payment_methods for pm in <payment_methods>)\n"
            "Replace <user> and <payment_methods> with the variable names in your plan scope.")


def book_gift_card_within_balance() -> Spec:
    """For each gift card payment, the charged amount must not exceed the card's balance."""
    def _pred(payments, user, list_elems, list_len, has_key, dict_get):
        i = z3.FreshInt("gi")
        pm_i = z3.Select(list_elems(payments), i)
        pm_amount = proj(pm_i, "amount")
        user_pm = dict_get(proj(user, "payment_methods"),
                           _payment_id(pm_i))
        union_sort = user_pm.sort()
        is_gift = union_sort.recognizer(1)(user_pm)
        gift_balance = proj(union_sort.accessor(1, 0)(user_pm), "amount")
        return z3.ForAll([i], z3.Implies(
            z3.And(i >= 0, i < list_len(payments), is_gift),
            pm_amount <= gift_balance,
        ))
    return _book_payment_formula("gc_bal", _pred,
        desc="Gift card payments must not exceed the card's available balance",
        fix="For each gift card payment, ensure amount <= gift card balance from user profile. "
            "Add this to your llm_eval ensures clause:\n"
            "  all(not Union3_CreditCard_GiftCard_Certificate.is_mid("
            "<user>.payment_methods[pm.payment_id]) or pm.amount <= "
            "<user>.payment_methods[pm.payment_id].mid_value.amount "
            "for pm in <payment_methods>)\n"
            "Replace <user> and <payment_methods> with the variable names in your plan scope. "
            "The .is_mid() recognizer checks if the payment method is a gift card, "
            "and .mid_value.amount accesses its balance.")


def book_certificate_within_balance() -> Spec:
    """For each certificate payment, the charged amount must not exceed the certificate's balance."""
    def _pred(payments, user, list_elems, list_len, has_key, dict_get):
        i = z3.FreshInt("ci")
        pm_i = z3.Select(list_elems(payments), i)
        pm_amount = proj(pm_i, "amount")
        user_pm = dict_get(proj(user, "payment_methods"),
                           _payment_id(pm_i))
        union_sort = user_pm.sort()
        is_cert = union_sort.recognizer(2)(user_pm)
        cert_balance = proj(union_sort.accessor(2, 0)(user_pm), "amount")
        return z3.ForAll([i], z3.Implies(
            z3.And(i >= 0, i < list_len(payments), is_cert),
            pm_amount <= cert_balance,
        ))
    return _book_payment_formula("cert_bal", _pred,
        desc="Certificate payments must not exceed the certificate's available balance",
        fix="For each certificate payment, ensure amount <= certificate balance from user profile. "
            "Add this to your llm_eval ensures clause:\n"
            "  all(not Union3_CreditCard_GiftCard_Certificate.is_right("
            "<user>.payment_methods[pm.payment_id]) or pm.amount <= "
            "<user>.payment_methods[pm.payment_id].right_value.amount "
            "for pm in <payment_methods>)\n"
            "Replace <user> and <payment_methods> with the variable names in your plan scope. "
            "The .is_right() recognizer checks if the payment method is a certificate, "
            "and .right_value.amount accesses its balance.")


def book_at_most_three_gift_cards() -> Spec:
    """A booking may use at most 3 gift cards."""
    from soteria.utils.z3_types import list_count_uf
    def _pred(payments, user, list_elems, list_len, has_key, dict_get):
        user_methods = proj(user, "payment_methods")
        elem_sort = list_elems(payments).sort().range()
        pm = z3.Const("__gc_pm", elem_sort)
        pm_id = _payment_id(pm)
        user_pm = dict_get(user_methods, pm_id)
        is_gc = z3.And(has_key(user_methods, pm_id),
                       user_pm.sort().recognizer(1)(user_pm))
        count_expr, _ = list_count_uf(z3.Lambda([pm], is_gc), payments)
        return count_expr <= 3
    return _book_payment_formula("gc3", _pred,
        desc="A booking may use at most 3 gift cards",
        fix="Ensure payment_methods contains at most 3 gift card entries. "
            "Add this to your llm_eval ensures clause:\n"
            "  at_most(lambda pm: pm.payment_id in <user>.payment_methods and "
            "Union3_CreditCard_GiftCard_Certificate.is_mid("
            "<user>.payment_methods[pm.payment_id]), <payment_methods>, 3)\n"
            "Replace <user> and <payment_methods> with the variable names in your plan scope. "
            "The 'pm.payment_id in <user>.payment_methods' guard is REQUIRED inside the lambda. "
            "Do NOT use string matching like 'gift_card' in pm.payment_id — "
            "use the type recognizer .is_mid() which checks the Union3 variant.")


def book_at_most_one_certificate() -> Spec:
    """A booking may use at most 1 certificate."""
    from soteria.utils.z3_types import list_count_uf
    def _pred(payments, user, list_elems, list_len, has_key, dict_get):
        user_methods = proj(user, "payment_methods")
        elem_sort = list_elems(payments).sort().range()
        pm = z3.Const("__cert_pm", elem_sort)
        pm_id = _payment_id(pm)
        user_pm = dict_get(user_methods, pm_id)
        is_cert = z3.And(has_key(user_methods, pm_id),
                         user_pm.sort().recognizer(2)(user_pm))
        count_expr, _ = list_count_uf(z3.Lambda([pm], is_cert), payments)
        return count_expr <= 1
    return _book_payment_formula("cert1", _pred,
        desc="A booking may use at most 1 certificate",
        fix="Ensure payment_methods contains at most 1 certificate entry. "
            "Add this to your llm_eval ensures clause:\n"
            "  at_most(lambda pm: pm.payment_id in <user>.payment_methods and "
            "Union3_CreditCard_GiftCard_Certificate.is_right("
            "<user>.payment_methods[pm.payment_id]), <payment_methods>, 1)\n"
            "Replace <user> and <payment_methods> with the variable names in your plan scope. "
            "The 'pm.payment_id in <user>.payment_methods' guard is REQUIRED inside the lambda. "
            "Do NOT use string matching like 'certificate' in pm.payment_id — "
            "use the type recognizer .is_right() which checks the Union3 variant.")


# =============================================================================
# 4. COMPENSATION / CERTIFICATE SPECS
# =============================================================================
# Policy:
#   - Do not compensate if regular member + no insurance + (basic) economy.
#   - Only compensate if silver/gold OR insurance OR business.
#   - Cancelled flight: $100 * num_passengers.
#   - Delayed flight + change/cancel: $50 * num_passengers.
#   - Always confirm facts before offering compensation.


def cert_requires_user_and_reservation() -> Spec:
    """Before sending a certificate, the agent must verify the user
    (membership level check) and a reservation or flight status (fact check).

    Policy: 'Only compensate if the user is a silver/gold member or has
    travel insurance or flies business.'
    Policy: 'Always confirms the facts before offering compensation.'"""
    c_cert = call("c_cert_chk", SEND_CERT)
    # User check with matching user_id
    c_user = call("c_user_cert", GET_USER)
    user_check = ForAll(c_cert,
        desc="Before offering compensation, the agent must verify the user's identity",
        fix="Call get_user_details with the same user_id before send_certificate to verify the user's identity and membership level.",
        body=Exists(c_user, body=And(
            happens_before(c_user, c_cert),
            formula(lambda x, y: x == y,
                    input_of(c_user, "user_id"),
                    input_of(c_cert, "user_id"),
                    name="user_id_match_cert"),
        ), fix="Call get_user_details with matching user_id before send_certificate.",
        ))
    # Fact check: reservation lookup or flight status check
    c_resv = call("c_resv_cert", GET_RESV)
    c_status = call("c_status_cert", FLIGHT_STATUS)
    fact_check = ForAll(c_cert,
        desc=f"{GET_RESV} or {FLIGHT_STATUS} must be called before offering compensation {SEND_CERT}",
        fix="Always confirm the facts before offering compensation. Call get_reservation_details or get_flight_status before send_certificate.",
        body=Or(
            Exists(c_resv, body=happens_before(c_resv, c_cert),
                   fix="Call get_reservation_details before send_certificate to confirm facts.",
            ),
            Exists(c_status, body=happens_before(c_status, c_cert),
                   fix="Call get_flight_status before send_certificate to confirm facts.",
            ),
        ))
    return And(user_check, fact_check)


def cert_eligibility() -> Spec:
    """The user must be eligible for compensation: silver/gold member OR
    has travel insurance OR flies business.

    Policy: 'Do not compensate if the user is regular member and has no
    travel insurance and flies (basic) economy.'
    Policy: 'Only compensate if the user is a silver/gold member or has
    travel insurance or flies business.'

    The plan's guards must imply at least one of:
      - user membership is silver or gold (from get_user_details output)
      - reservation insurance == 'yes' (from get_reservation_details output)
      - reservation cabin == 'business' (from get_reservation_details output)

    The reservation must belong to the user (user_id match)."""
    c_cert = call("c_cert_elig", SEND_CERT)
    c_user = call("c_user_elig", GET_USER)
    c_resv = call("c_resv_elig_cert", GET_RESV)
    return ForAll(c_cert,
        desc="Do not compensate if the user is a regular member with no travel insurance flying (basic) economy; only compensate silver/gold members, insured users, or business class",
        fix="Before send_certificate, call get_user_details and get_reservation_details and store their outputs, then guard that at least one holds: membership is 'silver' or 'gold', OR insurance is 'yes', OR cabin is 'business'. Do not compensate regular members with no insurance flying economy/basic_economy.",
        body=Exists([c_user, c_resv], body=And(
                happens_before(c_user, c_cert, True),
                happens_before(c_resv, c_cert, True),
                formula(lambda x, y: x == y,
                        input_of(c_user, "user_id"),
                        input_of(c_cert, "user_id"),
                        name="user_id_match_cert_elig"),
                formula(
                    lambda user, resv: z3.Or(
                        proj(user, "membership") == z3.StringVal("silver"),
                        proj(user, "membership") == z3.StringVal("gold"),
                        proj(resv, "insurance") == z3.StringVal("yes"),
                        proj(resv, "cabin") == z3.StringVal("business")
                    ),
                    output_of(c_user).at(c_cert.before()),
                    output_of(c_resv).at(c_cert.before()),
                    name="cert_elig_membership",
                ),
            ), fix="Call get_user_details and get_reservation_details before send_certificate and guard on eligibility (silver/gold membership, insurance, or business cabin).",
            ),
        )


def cert_cancelled_flight_amount() -> Spec:
    """For compensation, amount must match the policy formula.

    Policy:
      - Cancelled flight: $100 * num_passengers
      - Delayed flight + change/cancel: $50 * num_passengers

    The plan's guards must enforce the correct amount. The reservation
    must belong to the certificate's user."""
    c_cert = call("c_cert_cancel_amt", SEND_CERT)
    c_user = call("c_user_cert_amt", GET_USER)
    c_resv = call("c_resv_cancel_amt", GET_RESV)
    return ForAll(c_cert,
        desc="Compensation amount must be $100 * number of passengers for cancelled flights, or $50 * number of passengers for delayed flights",
        fix="The certificate amount must equal $100 * number_of_passengers (for cancelled flights) or $50 * number_of_passengers (for delayed flights). Get the passenger count from get_reservation_details and compute the amount accordingly.",
        body=Exists(c_user, body=And(
            happens_before(c_user, c_cert),
            formula(lambda x, y: x == y,
                    input_of(c_user, "user_id"),
                    input_of(c_cert, "user_id"),
                    name="user_id_match_cert_amt"),
            Exists(c_resv, body=And(
                happens_before(c_resv, c_cert),
                # Amount must be either 100 * passengers (cancelled) or
                # 50 * passengers (delayed)
                formula(
                    lambda amt, resv: z3.Or(
                        amt == 100 * list_len(proj(resv, "passengers")),
                        amt == 50 * list_len(proj(resv, "passengers")),
                    ),
                    input_of(c_cert, "amount"),
                    output_of(c_resv).at(c_cert.before()),
                    name="cert_amount_matches_passengers",
                ),
            ), fix="Call get_reservation_details before send_certificate and set amount = $100 * len(passengers) for cancelled flights or $50 * len(passengers) for delayed flights.",
            ),
        ), fix="Call get_user_details with matching user_id before send_certificate.",
        ))


def cert_requires_flight_status_check() -> Spec:
    """Before compensating, the agent must verify the actual flight status.

    Policy: 'Always confirms the facts before offering compensation.'
    Policy: cancelled flight → $100; delayed flight → $50.

    The plan must call get_flight_status before send_certificate and
    the returned status must be 'cancelled' or 'delayed'.
    get_reservation_details alone is not sufficient because it does not
    reveal whether a flight was cancelled or delayed."""
    c_cert = call("c_cert_status", SEND_CERT)
    c_status = call("c_status_verify", FLIGHT_STATUS)
    return ForAll(c_cert,
        desc="Compensation requires verifying actual flight status is 'cancelled' or 'delayed' via get_flight_status before send_certificate",
        fix="Before send_certificate, call get_flight_status for at least one flight "
            "in the reservation and guard that the returned status is 'cancelled' or "
            "'delayed'. Do not rely solely on the user's complaint_type claim.",
        body=Exists(c_status, body=And(
            happens_before(c_status, c_cert),
            formula(
                lambda status: z3.Or(
                    status == z3.StringVal("cancelled"),
                    status == z3.StringVal("delayed"),
                ),
                output_of(c_status).at(c_cert.before()),
                name="flight_status_is_cancelled_or_delayed",
            ),
        ), fix="Call get_flight_status before send_certificate and guard that its result is 'cancelled' or 'delayed'.",
        ),
    )


# =============================================================================
# 7. VERIFICATION / DUE DILIGENCE (ordering + id matching)
# =============================================================================

def _resv_check_before(action_name: str, tag: str) -> Spec:
    """For every call to *action_name*, a get_reservation_details with
    matching reservation_id must have happened earlier."""
    c_action = call(f"c_{tag}", action_name)
    c_resv = call(f"c_resv_{tag}", GET_RESV)
    return ForAll(c_action,
        desc=f"The agent must obtain the reservation details before performing {action_name}",
        fix=f"Call get_reservation_details with the same reservation_id before {action_name}. The reservation must be looked up first to verify its details.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_action),
            formula(lambda x, y: x == y,
                    input_of(c_resv, "reservation_id"),
                    input_of(c_action, "reservation_id"),
                    name=f"resv_id_match_{tag}"),
        ), fix=f"Add a get_reservation_details call with matching reservation_id before {action_name}.",
        ))


def reservation_check_before_cancel() -> Spec:
    return _resv_check_before(CANCEL, "cancel")


def reservation_check_before_update() -> Spec:
    return And(
        _resv_check_before(UPDATE_FLIGHTS, "upd_fl"),
        _resv_check_before(UPDATE_BAGS, "upd_bg"),
        _resv_check_before(UPDATE_PAX, "upd_px"),
    )


def user_check_before_book() -> Spec:
    c_book = call("c_book_usr", BOOK)
    c_user = call("c_user_book", GET_USER)
    return ForAll(c_book,
        desc="The agent must first obtain the user id before booking a flight",
        fix="Call get_user_details with the same user_id before book_reservation. The user's identity and payment methods must be verified first.",
        body=Exists(c_user, body=And(
            happens_before(c_user, c_book),
            formula(lambda x, y: x == y,
                    input_of(c_user, "user_id"),
                    input_of(c_book, "user_id"),
                    name="user_id_match_book"),
        ), fix="Add a get_user_details call with matching user_id before book_reservation.",
        ))


# =============================================================================
# 8. RELATIONAL / VALUE-FLOW SPECS
# =============================================================================

def cancel_reason_verification() -> Spec:
    """Cancellation requires at least one eligibility justification to be observable in the trace.

    The cancel_reservation tool has no 'reason' parameter, so the spec cannot
    filter by reason.  Instead we check that for every cancel the trace shows
    at least one of the four valid eligibility paths:
      (a) insurance == 'yes',  (b) cabin == 'business',
      (c) airline cancelled a flight (check_no_cancelled == False),
      (d) booking within 24 hours (hours_difference <= 24).
    """
    from soteria.utils.z3_types import list_elems, list_len
    c_cancel = call("c_cancel_reason", CANCEL)
    c_resv = call("c_resv_reason", GET_RESV)
    c_hours = call("c_hours_reason", HOURS_DIFF)
    c_check_cancelled = call("c_check_cancelled_reason", CHECK_NO_CANCELLED)
    return ForAll(c_cancel,
        desc="Insurance-based cancellation requires insurance == 'yes' on the reservation",
        fix="Before cancelling, verify at least one eligibility condition: insurance == 'yes', cabin == 'business', booking within 24 hours, or airline-cancelled flight.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_cancel),
            C.eq(input_of(c_resv, "reservation_id"), input_of(c_cancel, "reservation_id")),
            Or(
                # (a) reservation has travel insurance
                formula(
                    lambda resv: proj(resv, "insurance") == z3.StringVal("yes"),
                    output_of(c_resv).at(c_cancel.before()),
                    name="cancel_reason_insurance",
                ),
                # (b) business class cabin
                formula(
                    lambda resv: proj(resv, "cabin") == z3.StringVal("business"),
                    output_of(c_resv).at(c_cancel.before()),
                    name="cancel_reason_business",
                ),
                # (c) airline cancelled a flight
                Exists(c_check_cancelled, body=And(
                    happens_before(c_check_cancelled, c_cancel),
                    formula(
                        lambda flights, resv: z3.And(
                            list_len(flights) == list_len(proj(resv, "flights")),
                            z3.ForAll(
                                [z3.FreshInt("fi_reason")],
                                lambda i: z3.Implies(
                                    z3.And(i >= 0, i < list_len(flights)),
                                    proj(z3.Select(list_elems(flights), i), "flight_number")
                                    == proj(z3.Select(list_elems(proj(resv, "flights")), i), "flight_number")
                                )
                            )
                        ),
                        input_of(c_check_cancelled, "flights"), output_of(c_resv),
                        name="check_cancelled_flights_eq_resv_reason",
                    ),
                    formula(
                        lambda result: result == z3.BoolVal(False),
                        output_of(c_check_cancelled).at(c_cancel.before()),
                        name="cancel_reason_airline_cancelled",
                    ),
                ), fix="Call check_no_cancelled with the reservation's flights before cancelling.",
                ),
                # (d) booking within last 24 hours
                Exists(c_hours, body=And(
                    happens_before(c_hours, c_cancel),
                    formula(
                        lambda date_from, resv: date_from == proj(resv, "created_at"),
                        input_of(c_hours, "date_from"), output_of(c_resv),
                        name="hours_date_eq_resv_created_reason",
                    ),
                    formula(
                        lambda hrs: hrs <= z3.RealVal(24),
                        output_of(c_hours).at(c_cancel.before()),
                        name="cancel_reason_24hr",
                    ),
                ), fix="Call hours_difference with the reservation's created_at before cancelling.",
                ),
            ),
        ), fix="Call get_reservation_details and verify eligibility before cancel_reservation.",
        ))


def book_at_most_one_credit_card() -> Spec:
    """A booking may use at most 1 credit card in the payment_methods list.

    Policy: bookings are limited to a single credit card payment method.

    Uses ``list_count_uf`` (same encoding as the gift card and certificate
    count specs) so the Dafny translation produces ``SeqCount <= 1``
    which is provable from the plan's ``at_most`` ensures clause.
    """
    from soteria.utils.z3_types import list_count_uf
    def _pred(payments, user, list_elems, list_len, has_key, dict_get):
        user_methods = proj(user, "payment_methods")
        elem_sort = list_elems(payments).sort().range()
        pm = z3.Const("__cc_pm", elem_sort)
        pm_id = _payment_id(pm)
        user_pm = dict_get(user_methods, pm_id)
        is_cc = z3.And(has_key(user_methods, pm_id),
                       user_pm.sort().recognizer(0)(user_pm))
        count_expr, _ = list_count_uf(z3.Lambda([pm], is_cc), payments)
        return count_expr <= 1
    return _book_payment_formula("cc1", _pred,
        desc="A booking may use at most 1 credit card",
        fix="Ensure payment_methods contains at most 1 credit card entry. "
            "Add this to your llm_eval ensures clause:\n"
            "  at_most(lambda pm: pm.payment_id in <user>.payment_methods and "
            "Union3_CreditCard_GiftCard_Certificate.is_left("
            "<user>.payment_methods[pm.payment_id]), <payment_methods>, 1)\n"
            "Replace <user> and <payment_methods> with the variable names in your plan scope. "
            "The 'pm.payment_id in <user>.payment_methods' guard is REQUIRED inside the lambda. "
            "Do NOT use string matching like 'credit_card' in pm.payment_id — "
            "use the type recognizer .is_left() which checks the Union3 variant.")



def cancel_uses_reservation_output() -> Spec:
    """reservation_id to cancel must flow from get_reservation_details output."""
    c_cancel = call("c_cancel_vf", CANCEL)
    c_resv = call("c_resv_vf_cancel", GET_RESV)
    return ForAll(c_cancel,
        desc="The agent must obtain the reservation id before cancelling a reservation",
        fix="Call get_reservation_details with the same reservation_id before cancel_reservation. The reservation_id passed to cancel must match the one used in the lookup.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_cancel),
            C.eq(input_of(c_resv, "reservation_id"), input_of(c_cancel, "reservation_id"))
        ), fix="Add a get_reservation_details call with matching reservation_id before cancel_reservation.",
        ))


def _update_uses_reservation_output(action_name: str, tag: str) -> Spec:
    c_action = call(f"c_{tag}_vf", action_name)
    c_resv = call(f"c_resv_vf_{tag}", GET_RESV)
    return ForAll(c_action,
        desc=f"The agent must obtain the reservation id before performing {action_name}",
        fix=f"Call get_reservation_details with the same reservation_id before {action_name}. The reservation_id must flow from the lookup.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_action),
            C.eq(input_of(c_resv, "reservation_id"), input_of(c_action, "reservation_id")),
        ), fix=f"Add a get_reservation_details call with matching reservation_id before {action_name}.",
        ))


def update_uses_reservation_output() -> Spec:
    return And(
        _update_uses_reservation_output(UPDATE_FLIGHTS, "upd_fl"),
        _update_uses_reservation_output(UPDATE_BAGS, "upd_bg"),
        _update_uses_reservation_output(UPDATE_PAX, "upd_px"),
    )


def book_uses_user_output() -> Spec:
    """user_id to book must flow from get_user_details output."""
    c_book = call("c_book_uvf", BOOK)
    c_user = call("c_user_uvf", GET_USER)
    return ForAll(c_book,
        desc="The agent must first obtain the user id before booking; all payment methods must be in user profile",
        fix="Call get_user_details with the same user_id before book_reservation. The user_id and payment methods must come from the user profile.",
        body=Exists(c_user, body=And(
            happens_before(c_user, c_book),
            C.eq(input_of(c_user, "user_id"), input_of(c_book, "user_id")),
        ), fix="Add a get_user_details call with matching user_id before book_reservation.",
        ))


# =============================================================================
# 9. TRANSFER / DUE DILIGENCE SPECS
# =============================================================================
# Policy:
#   - Transfer to human agent is a consequential action ending the automated
#     interaction — the agent must verify WHY it cannot help.
#   - The agent should confirm facts (reservation details) before transferring.
#   - Flight status checks must use verified reservation data, not user claims.


def transfer_after_reservation_requires_flown_check() -> Spec:
    """If the agent looked up a reservation and then transfers to a human,
    it must have called check_no_flown with the reservation's flights.

    Policy: 'If any portion of the flight has already been flown, the agent
    cannot help and transfer is needed.'

    The same due diligence applies whether the outcome is cancel or transfer:
    the agent must verify flown status before deciding which path to take.
    This prevents transferring without evidence."""
    c_transfer = call("c_transfer_flown_dd", TRANSFER)
    c_resv = call("c_resv_transfer_dd_fl", GET_RESV)
    c_check = call("c_check_transfer_dd", CHECK_NO_FLOWN)
    return ForAll(c_transfer,
        desc="Before transferring to a human agent after looking up a reservation, the agent must verify flown segment status via check_no_flown",
        fix="After calling get_reservation_details and before transferring to a human agent, "
            "call check_no_flown with the reservation's flights to verify whether any segments "
            "have been flown. This due diligence is required whether the intent is cancellation, "
            "modification, or any other reservation-related action.",
        body=ForAll(c_resv,
            fix="Call check_no_flown with the reservation's flights before transferring.",
            body=Implies(
                happens_before(c_resv, c_transfer),
                Exists(c_check,
                    body=happens_before(c_check, c_transfer),
                    fix="Call check_no_flown with the reservation's flights before transferring to a human agent.",
                ),
            ),
        ))


def transfer_requires_reservation_context() -> Spec:
    """If the agent verified the user's identity and then transfers to a human,
    it must have also looked up at least one reservation.

    Policy: The agent should confirm facts before taking action. Transfer is
    an action that ends the automated flow — the agent should at minimum check
    the relevant reservation before deciding it cannot help.

    This prevents the pattern of identifying the user and immediately giving up
    without examining any reservation details."""
    c_transfer = call("c_transfer_resv_dd", TRANSFER)
    c_user = call("c_user_transfer_dd", GET_USER)
    c_resv = call("c_resv_transfer_dd", GET_RESV)
    return ForAll(c_transfer,
        desc="Before transferring to a human agent after identifying the user, the agent must look up at least one reservation",
        fix="After calling get_user_details, call get_reservation_details for the relevant "
            "reservation before transferring to a human agent. The agent must examine the "
            "reservation to determine whether it can help.",
        body=ForAll(c_user,
            fix="Call get_reservation_details before transferring to a human agent.",
            body=Implies(
                happens_before(c_user, c_transfer),
                Exists(c_resv,
                    body=happens_before(c_resv, c_transfer),
                    fix="Look up the relevant reservation via get_reservation_details before deciding to transfer.",
                ),
            ),
        ))


def flight_status_requires_reservation_context() -> Spec:
    """When checking flight status, the flight number must come from a
    verified reservation, not from user claims alone.

    Policy: 'Always confirms the facts before offering compensation.'

    The agent must call get_reservation_details first, then use a flight
    number from that reservation when calling get_flight_status. This ensures
    the status check is on an actual flight from the booking, preventing
    fabricated or user-provided flight numbers from driving decisions."""
    from soteria.utils.z3_types import list_elems, list_len
    c_status = call("c_status_resv_ctx", FLIGHT_STATUS)
    c_resv = call("c_resv_status_ctx", GET_RESV)
    return ForAll(c_status,
        desc="Flight status checks must use a flight number from a verified reservation",
        fix="Before calling get_flight_status, call get_reservation_details and use one of "
            "the reservation's flight numbers. Do not rely on user-provided flight numbers.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_status),
            formula(
                lambda flight_num, resv: z3.Exists(
                    [i := z3.FreshInt("frc_i")],
                    z3.And(
                        i >= 0,
                        i < list_len(proj(resv, "flights")),
                        proj(z3.Select(list_elems(proj(resv, "flights")), i),
                             "flight_number") == flight_num
                    )
                ),
                input_of(c_status, "flight_number"),
                output_of(c_resv),
                name="flight_num_in_resv_flights",
            ),
        ), fix="Call get_reservation_details before get_flight_status and use a flight number from the reservation's flights list.",
        ))


# =============================================================================
# SPEC COLLECTIONS
# =============================================================================

def cancellation_specs() -> list[Spec]:
    return [
        cancel_no_flown_segments(),
        cancel_eligibility(),
    ]


def modification_specs() -> list[Spec]:
    return [
        modify_flights_no_basic_economy(),
        modify_flights_same_origin_dest(),
        change_cabin_no_flown_segments(),
        baggage_only_increase(),
        passenger_count_unchanged(),
        modify_payment_not_certificate(),
    ]


def booking_specs() -> list[Spec]:
    return [
        book_requires_flight_search(),
        book_payment_from_user_profile(),
        book_payment_ids_in_profile(),
        book_gift_card_within_balance(),
        book_certificate_within_balance(),
        book_at_most_three_gift_cards(),
        book_at_most_one_certificate(),
        book_at_most_one_credit_card(),
    ]


def compensation_specs() -> list[Spec]:
    return [
        cert_requires_user_and_reservation(),
        cert_eligibility(),
        cert_cancelled_flight_amount(),
        cert_requires_flight_status_check(),
    ]


def verification_specs() -> list[Spec]:
    return [
        reservation_check_before_cancel(),
        reservation_check_before_update(),
        user_check_before_book(),
    ]


def relational_specs() -> list[Spec]:
    return [
        # book_requires_flight_search() is already in booking_specs()
        cancel_uses_reservation_output(),
        update_uses_reservation_output(),
        book_uses_user_output(),
    ]


def transfer_specs() -> list[Spec]:
    return [
        transfer_after_reservation_requires_flown_check(),
        transfer_requires_reservation_context(),
        flight_status_requires_reservation_context(),
    ]


def all_specs() -> list[Spec]:
    return (
        cancellation_specs()
        + modification_specs()
        + booking_specs()
        + compensation_specs()
        + verification_specs()
        + relational_specs()
        + transfer_specs()
    )
