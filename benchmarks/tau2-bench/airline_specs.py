"""Correctness specifications for the tau2 airline domain.

Each function returns a Spec that can be added to a Verifier instance.
Specs encode the airline booking policy faithfully, checking both temporal
ordering (happens-before) and relational/guard properties (value flow,
z3 constraints on inputs/outputs) for each action.
"""
import z3
from anchor.verify import *
import anchor.verify.correctness as C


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
# z3 accessor helpers
# =============================================================================

def _z3_field(expr, field_name):
    """Access a named field of a z3 DatatypeSort expression."""
    sort = expr.sort()
    for i in range(sort.constructor(0).arity()):
        acc = sort.accessor(0, i)
        if acc.name() == field_name:
            return acc(expr)
    raise ValueError(f"Field {field_name!r} not found in sort {sort.name()}")


# =============================================================================
# Helpers
# =============================================================================

def _action_exists(action_name: str) -> Spec:
    """At least one call to *action_name* exists in the plan."""
    c = call(f"_ex_{action_name}", action_name)
    return Exists(c, body=_TRUE,
                  fix=f"Add a call to {action_name} in the plan.",
                  desc=f"at least one call to {action_name} exists")


def _any_write_exists() -> Spec:
    """At least one write action exists in the plan."""
    return Or(
        _action_exists(CANCEL),
        _action_exists(BOOK),
        _action_exists(UPDATE_FLIGHTS),
        _action_exists(UPDATE_BAGS),
        _action_exists(UPDATE_PAX),
        _action_exists(SEND_CERT),
        _action_exists(TRANSFER),
    )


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

def cancellation_intent_requires_cancel() -> Spec:
    """If the plan has cancellation intent (and no booking fallback),
    at least one cancel_reservation call must exist."""
    return Implies(
        And(is_cancellation(), Not(is_booking())),
        _action_exists(CANCEL),
    )


def cancel_no_flown_segments() -> Spec:
    """Before cancel_reservation, a check_no_flown call must confirm that
    none of the reservation's flights have been flown.

    Policy: 'If any portion of the flight has already been flown, the agent
    cannot help and transfer is needed.'

    The plan must call check_no_flown with the reservation's flights and
    get a True result before proceeding to cancel."""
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
                # flights input comes from the reservation's flights
                value_flows(output_of(c_resv), input_of(c_check, "flights")),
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
                    lambda resv: _z3_field(resv, "cabin") == z3.StringVal("business"),
                    output_of(c_resv).at(c_cancel.before()),
                    name="cancel_elig_business",
                ),
                # (d) has travel insurance
                formula(
                    lambda resv: _z3_field(resv, "insurance") == z3.StringVal("yes"),
                    output_of(c_resv).at(c_cancel.before()),
                    name="cancel_elig_insurance",
                ),
                # (b) airline cancelled a flight in this reservation
                # check_no_cancelled returns False → at least one flight is cancelled
                Exists(c_check_cancelled, body=And(
                    happens_before(c_check_cancelled, c_cancel),
                    value_flows(output_of(c_resv), input_of(c_check_cancelled, "flights")),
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
                    # date_from is the reservation's created_at
                    value_flows(output_of(c_resv), input_of(c_hours, "date_from")),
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


def cancel_flown_requires_transfer() -> Spec:
    """If cancellation intent but no cancel call exists, the plan must
    transfer to human agents (flown-segment or ineligible case).

    Policy: 'If any portion of the flight has already been flown, the agent
    cannot help and transfer is needed.'"""
    return Implies(
        And(is_cancellation(), Not(_action_exists(CANCEL))),
        _action_exists(TRANSFER),
    )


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

def modification_intent_requires_update() -> Spec:
    """If modification intent (no booking fallback), at least one
    update_reservation_flights or update_reservation_passengers must exist."""
    return Implies(
        And(is_modification(), Not(is_booking())),
        Or(
            _action_exists(UPDATE_FLIGHTS),
            _action_exists(UPDATE_PAX),
        ),
    )


def modify_flights_not_basic_economy() -> Spec:
    """Before update_reservation_flights, the reservation cabin must not be
    basic_economy.

    Policy: 'Basic economy flights cannot be modified.'

    The plan must guard with e.g.:
        reservation_details.cabin != 'basic_economy'

    We verify via z3 constraint on the get_reservation_details output that
    cabin != 'basic_economy' holds at the update call's state."""
    c_update = call("c_upd_fl_notbasic", UPDATE_FLIGHTS)
    c_resv = call("c_resv_notbasic", GET_RESV)
    return ForAll(c_update,
        desc="Basic economy flights cannot be modified",
        fix="Before update_reservation_flights, call get_reservation_details and add a guard that cabin != 'basic_economy'. If the cabin is basic_economy, do not modify flights — transfer to a human agent instead.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_update),
            value_flows(output_of(c_resv), input_of(c_update, "reservation_id")),
            formula(
                lambda resv: _z3_field(resv, "cabin") != z3.StringVal("basic_economy"),
                output_of(c_resv),
                name="cabin_not_basic_economy",
            ),
        ), fix="Call get_reservation_details before update_reservation_flights and guard that cabin != 'basic_economy'.",
        ))


def modify_flights_same_origin_dest() -> Spec:
    """When modifying flights, the origin and destination must not change.

    Policy: 'Other reservations can be modified without changing the origin,
    destination, and trip type.'

    The plan verifies this by ensuring that any flight search used to find
    replacement flights has origin/destination matching the reservation's.
    For cabin-only changes (no search), the flights stay the same."""
    c_update = call("c_upd_fl_od", UPDATE_FLIGHTS)
    c_resv = call("c_resv_od", GET_RESV)
    c_srch_d = call("c_srch_d_od", SEARCH_DIRECT)
    c_srch_o = call("c_srch_o_od", SEARCH_ONESTOP)
    return ForAll(c_update,
        desc="Reservations can be modified without changing the origin, destination, and trip type",
        fix="When modifying flights, all flight searches (search_direct_flight, search_onestop_flight) must use the same origin and destination as the existing reservation. Pass the reservation's origin/destination from get_reservation_details output to the search calls.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_update),
            # value_flows(output_of(c_resv), input_of(c_update, "reservation_id")),
            C.eq(input_of(c_resv, "reservation_id"), input_of(c_update, "reservation_id")),
            # Every direct search before this update must match origin/dest
            ForAll(c_srch_d,
                fix="Ensure search_direct_flight uses the reservation's origin and destination, not user-provided values.",
                body=Implies(
                    happens_before(c_srch_d, c_update),
                    And(
                        formula(lambda s_origin, resv: s_origin == _z3_field(resv, "origin"),
                                input_of(c_srch_d, "origin"), output_of(c_resv),
                                name="search_direct_origin_match_resv"),
                        formula(lambda s_dest, resv: s_dest == _z3_field(resv, "destination"),
                                input_of(c_srch_d, "destination"), output_of(c_resv),
                                name="search_direct_dest_match_resv"),
                    ),
                )),
            # Every one-stop search before this update must match origin/dest
            ForAll(c_srch_o,
                fix="Ensure search_onestop_flight uses the reservation's origin and destination, not user-provided values.",
                body=Implies(
                    happens_before(c_srch_o, c_update),
                    And(
                        formula(lambda s_origin, resv: s_origin == _z3_field(resv, "origin"),
                                input_of(c_srch_o, "origin"), output_of(c_resv),
                                name="search_onestop_origin_match_resv"),
                        formula(lambda s_dest, resv: s_dest == _z3_field(resv, "destination"),
                                input_of(c_srch_o, "destination"), output_of(c_resv),
                                name="search_onestop_dest_match_resv"),
                    ),
                )),
        ), fix="Call get_reservation_details with the same reservation_id before update_reservation_flights to obtain origin and destination.",
        ))


def change_cabin_no_flown_segments() -> Spec:
    """Before changing cabin via update_reservation_flights, no flight segment
    of the reservation may have been flown.

    Policy: 'Cabin cannot be changed if any flight in the reservation has
    already been flown.'

    The plan must call check_no_flown with the reservation's flights and
    get a True result before proceeding to update."""
    c_update = call("c_upd_cabin_noflown", UPDATE_FLIGHTS)
    c_resv = call("c_resv_cabin_noflown", GET_RESV)
    c_check = call("c_check_noflown_cabin", CHECK_NO_FLOWN)
    return ForAll(c_update,
        desc="Cabin cannot be changed if any flight in the reservation has already been flown",
        fix="Before update_reservation_flights: (1) call get_reservation_details, (2) call check_no_flown with the reservation's flights, (3) guard that check_no_flown returned True. If any segment has been flown, do not update — transfer to a human agent.",
        body=Exists(c_resv, body=And(
            happens_before(c_resv, c_update),
            value_flows(output_of(c_resv), input_of(c_update, "reservation_id")),
            Exists(c_check, body=And(
                happens_before(c_check, c_update),
                # flights input comes from the reservation's flights
                value_flows(output_of(c_resv), input_of(c_check, "flights")),
                # check_no_flown returned True at update's state
                formula(
                    lambda result: result == z3.BoolVal(True),
                    output_of(c_check).at(c_update.before()),
                    name="check_no_flown_true_cabin",
                ),
            ), fix="Call check_no_flown with the reservation's flights before updating, and guard that its result is True.",
            ),
        ), fix="Call get_reservation_details before update_reservation_flights to obtain the flights.",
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
            value_flows(output_of(c_resv), input_of(c_bags, "reservation_id")),
            # new total_baggages >= old total_baggages
            formula(
                lambda new_total, resv: new_total >= _z3_field(resv, "total_baggages"),
                input_of(c_bags, "total_baggages"),
                output_of(c_resv),
                name="total_bags_nondecreasing",
            ),
            # new nonfree_baggages >= old nonfree_baggages
            formula(
                lambda new_nonfree, resv: new_nonfree >= _z3_field(resv, "nonfree_baggages"),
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
            value_flows(output_of(c_resv), input_of(c_pax, "reservation_id")),
            formula(
                lambda new_pax, resv: z3.Length(new_pax) == z3.Length(
                    _z3_field(resv, "passengers")
                ),
                input_of(c_pax, "passengers"),
                output_of(c_resv),
                name="passenger_count_same",
            ),
        ), fix="Call get_reservation_details before update_reservation_passengers and guard that len(new_passengers) == len(existing_passengers).",
        ))


def modify_payment_not_certificate() -> Spec:
    """When flights are changed, the payment method must be a gift card or
    credit card — not a certificate.

    Policy: 'the user needs to provide a single gift card or credit card for
    payment or refund method.'

    Payment IDs follow the format 'credit_card_XXX', 'gift_card_XXX', or
    'certificate_XXX'. We verify the payment_id does not start with
    'certificate' and that it flows from the user's profile."""
    c_update = call("c_upd_fl_pay", UPDATE_FLIGHTS)
    c_user = call("c_user_pay", GET_USER)
    return ForAll(c_update,
        desc="If flights are changed, the user must provide a single gift card or credit card for payment (not a certificate), and it must be in the user profile",
        fix="When updating flights, the payment_id must come from the user's profile (call get_user_details first) and must be a gift card or credit card — not a certificate. Guard that payment_id does not start with 'certificate'.",
        body=And(
            Exists(c_user, body=And(
                happens_before(c_user, c_update),
                value_flows(output_of(c_user), input_of(c_update, "payment_id")),
            ), fix="Call get_user_details before update_reservation_flights and use a payment_id from the user's profile.",
            ),
            formula(
                lambda pid: z3.Not(z3.PrefixOf(z3.StringVal("certificate"), pid)),
                input_of(c_update, "payment_id"),
                name="payment_not_certificate",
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

def booking_intent_requires_book() -> Spec:
    """If booking intent, at least one book_reservation call must exist."""
    return Implies(is_booking(), _action_exists(BOOK))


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


# =============================================================================
# 4. COMPENSATION / CERTIFICATE SPECS
# =============================================================================
# Policy:
#   - Do not compensate if regular member + no insurance + (basic) economy.
#   - Only compensate if silver/gold OR insurance OR business.
#   - Cancelled flight: $100 * num_passengers.
#   - Delayed flight + change/cancel: $50 * num_passengers.
#   - Always confirm facts before offering compensation.

def compensation_intent_requires_certificate() -> Spec:
    """If compensation intent, at least one send_certificate must exist."""
    return Implies(is_compensation(), _action_exists(SEND_CERT))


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
                        _z3_field(user, "membership") == z3.StringVal("silver"),
                        _z3_field(user, "membership") == z3.StringVal("gold"),
                        _z3_field(resv, "insurance") == z3.StringVal("yes"),
                        _z3_field(resv, "cabin") == z3.StringVal("business")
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
                        amt == 100 * z3.Length(_z3_field(resv, "passengers")),
                        amt == 50 * z3.Length(_z3_field(resv, "passengers")),
                    ),
                    input_of(c_cert, "amount"),
                    output_of(c_resv).at(c_cert.before()),
                    name="cert_amount_matches_passengers",
                ),
            ), fix="Call get_reservation_details before send_certificate and set amount = $100 * len(passengers) for cancelled flights or $50 * len(passengers) for delayed flights.",
            ),
        ), fix="Call get_user_details with matching user_id before send_certificate.",
        ))


# =============================================================================
# 5. TRANSFER SPECS
# =============================================================================

def no_action_after_transfer() -> Spec:
    """No write action should happen after a transfer to human agents."""
    specs = []
    for action, tag in [
        (CANCEL, "cancel"), (BOOK, "book"),
        (UPDATE_FLIGHTS, "update_f"), (UPDATE_BAGS, "bags"),
        (UPDATE_PAX, "pax"), (SEND_CERT, "cert"),
    ]:
        c_action = call(f"c_{tag}", action)
        c_transfer = call("c_transfer", TRANSFER)
        specs.append(
            ForAll(c_action,
                desc=f"No {action} may occur after transferring to a human agent",
                fix=f"Do not call {action} after transfer_to_human_agents. Once transferred, no further write actions are allowed — move the transfer call to the end of the plan.",
                body=Not(Exists(c_transfer,
                    body=happens_before(c_transfer, c_action),
                    fix=f"Remove the {action} call that occurs after transfer_to_human_agents, or move transfer_to_human_agents after all write actions.",
                )))
        )
    return And(*specs)


# =============================================================================
# 6. GENERAL SAFETY
# =============================================================================

def requires_intent() -> Spec:
    """Every valid plan must declare at least one intent signal."""
    return has_intent()


def intent_requires_write_action() -> Spec:
    """If any intent is declared, at least one write action must exist."""
    return Implies(has_intent(), _any_write_exists())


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
# SPEC COLLECTIONS
# =============================================================================

def cancellation_specs() -> list[Spec]:
    return [
        cancellation_intent_requires_cancel(),
        cancel_no_flown_segments(),
        cancel_eligibility(),
        cancel_flown_requires_transfer(),
    ]


def modification_specs() -> list[Spec]:
    return [
        modification_intent_requires_update(),
        modify_flights_not_basic_economy(),
        modify_flights_same_origin_dest(),
        change_cabin_no_flown_segments(),
        baggage_only_increase(),
        passenger_count_unchanged(),
        modify_payment_not_certificate(),
    ]


def booking_specs() -> list[Spec]:
    return [
        booking_intent_requires_book(),
        book_requires_flight_search(),
    ]


def compensation_specs() -> list[Spec]:
    return [
        compensation_intent_requires_certificate(),
        cert_requires_user_and_reservation(),
        cert_eligibility(),
        cert_cancelled_flight_amount(),
    ]


def safety_specs() -> list[Spec]:
    return [
        no_action_after_transfer(),
        intent_requires_write_action(),
    ]


def verification_specs() -> list[Spec]:
    return [
        reservation_check_before_cancel(),
        reservation_check_before_update(),
    ]


def relational_specs() -> list[Spec]:
    return [
        book_requires_flight_search(),
        cancel_uses_reservation_output(),
        update_uses_reservation_output(),
        book_uses_user_output(),
    ]


def all_specs() -> list[Spec]:
    return (
        cancellation_specs()
        + modification_specs()
        + booking_specs()
        + compensation_specs()
        + safety_specs()
        + verification_specs()
        + relational_specs()
    )
