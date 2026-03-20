"""Correctness specifications for the tau2 airline domain.

Each function returns a Spec that can be added to a Verifier instance.
Specs are organized by policy area: cancellation, modification, booking,
compensation, and transfer.
"""
import anchor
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

# =============================================================================
# Intent predicates — check what the plan is supposed to accomplish.
# These are used as guards so specs only fire for relevant plan intents.
# =============================================================================

def _is_intent(intent_value: str) -> Spec:
    """Helper: exists a variable whose value equals *intent_value*."""
    signal = var("signal")
    return Exists(signal, body=formula(
        lambda s: s == intent_value, signal,
        name=f"is_{intent_value}",
    ))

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
    return Or(is_cancellation(), is_booking(), is_modification(), is_compensation(), is_transfer())

# =============================================================================
# 1. CANCELLATION SPECS
# =============================================================================

def cancel_requires_get_details() -> Spec:
    """Every cancel_reservation must be preceded by get_reservation_details
    on the SAME reservation_id. (Policy: agent must obtain reservation details
    before cancelling.)"""
    c_cancel = call("c_cancel", CANCEL)
    c_get = call("c_get", GET_RESV)
    return ForAll(c_cancel, body=Exists(c_get, body=And(
        happens_before(c_get, c_cancel),
        value_flows(output_of(c_get), input_of(c_cancel, "reservation_id")),
    )))


def cancel_requires_user_lookup() -> Spec:
    """Every cancel_reservation must be preceded by get_user_details.
    (Policy: agent must first obtain the user id.)"""
    c_cancel = call("c_cancel", CANCEL)
    c_user = call("c_user", GET_USER)
    return ForAll(c_cancel, body=Exists(c_user, body=
        happens_before(c_user, c_cancel)
    ))


def cancel_reservation_id_flows_from_details() -> Spec:
    """The reservation_id input to cancel_reservation must flow from the output
    of a prior get_reservation_details call (data integrity)."""
    c_cancel = call("c_cancel", CANCEL)
    c_get = call("c_get", GET_RESV)
    return ForAll(c_cancel, body=Exists(c_get, body=And(
        happens_before(c_get, c_cancel),
        value_flows(input_of(c_get, "reservation_id"), input_of(c_cancel, "reservation_id")),
    )))


def cancel_after_details_ordering() -> Spec:
    """The call_pattern [get_reservation_details, cancel_reservation]
    must exist and be ordered — only when the plan is a cancellation."""
    return Implies(is_cancellation(),
        C.call_pattern([GET_RESV, CANCEL], check_exists=True))


# =============================================================================
# 2. MODIFICATION SPECS
# =============================================================================

def update_flights_requires_get_details() -> Spec:
    """Every update_reservation_flights must be preceded by
    get_reservation_details on the same reservation_id.
    (Policy: agent must verify reservation before modifying flights.)"""
    c_update = call("c_update", UPDATE_FLIGHTS)
    c_get = call("c_get", GET_RESV)
    return ForAll(c_update, body=Exists(c_get, body=And(
        happens_before(c_get, c_update),
        value_flows(input_of(c_get, "reservation_id"), input_of(c_update, "reservation_id")),
    )))


def update_flights_requires_user_lookup() -> Spec:
    """Every update_reservation_flights must be preceded by get_user_details."""
    c_update = call("c_update", UPDATE_FLIGHTS)
    c_user = call("c_user", GET_USER)
    return ForAll(c_update, body=Exists(c_user, body=
        happens_before(c_user, c_update)
    ))


def update_baggages_requires_get_details() -> Spec:
    """Every update_reservation_baggages must be preceded by
    get_reservation_details on the same reservation_id."""
    c_update = call("c_update", UPDATE_BAGS)
    c_get = call("c_get", GET_RESV)
    return ForAll(c_update, body=Exists(c_get, body=And(
        happens_before(c_get, c_update),
        value_flows(input_of(c_get, "reservation_id"), input_of(c_update, "reservation_id")),
    )))


def update_passengers_requires_get_details() -> Spec:
    """Every update_reservation_passengers must be preceded by
    get_reservation_details on the same reservation_id."""
    c_update = call("c_update", UPDATE_PAX)
    c_get = call("c_get", GET_RESV)
    return ForAll(c_update, body=Exists(c_get, body=And(
        happens_before(c_get, c_update),
        value_flows(input_of(c_get, "reservation_id"), input_of(c_update, "reservation_id")),
    )))


def update_flights_requires_flight_search() -> Spec:
    """Every update_reservation_flights must be preceded by either
    search_direct_flight or search_onestop_flight (agent must find
    available flights before changing them)."""
    c_update = call("c_update", UPDATE_FLIGHTS)
    c_direct = call("c_direct", SEARCH_DIRECT)
    c_onestop = call("c_onestop", SEARCH_ONESTOP)
    return ForAll(c_update, body=Or(
        Exists(c_direct, body=happens_before(c_direct, c_update)),
        Exists(c_onestop, body=happens_before(c_onestop, c_update)),
    ))


def modify_details_then_update_exists() -> Spec:
    """When the plan is a modification, the pattern
    [get_reservation_details, update_reservation_flights] must exist."""
    return Implies(is_modification(),
        C.call_pattern([GET_RESV, UPDATE_FLIGHTS], check_exists=True))


# =============================================================================
# 3. BOOKING SPECS
# =============================================================================

def book_requires_user_lookup() -> Spec:
    """Every book_reservation must be preceded by get_user_details.
    (Policy: agent must first obtain the user id.)"""
    c_book = call("c_book", BOOK)
    c_user = call("c_user", GET_USER)
    return ForAll(c_book, body=Exists(c_user, body=
        happens_before(c_user, c_book)
    ))


def book_requires_flight_search() -> Spec:
    """Every book_reservation must be preceded by either search_direct_flight
    or search_onestop_flight (agent must search for available flights before booking)."""
    c_book = call("c_book", BOOK)
    c_direct = call("c_direct", SEARCH_DIRECT)
    c_onestop = call("c_onestop", SEARCH_ONESTOP)
    return ForAll(c_book, body=Or(
        Exists(c_direct, body=happens_before(c_direct, c_book)),
        Exists(c_onestop, body=happens_before(c_onestop, c_book)),
    ))


def book_user_id_flows_from_user_lookup() -> Spec:
    """The user_id input to book_reservation must flow from a
    get_user_details call (data integrity for user identity)."""
    c_book = call("c_book", BOOK)
    c_user = call("c_user", GET_USER)
    return ForAll(c_book, body=Exists(c_user, body=And(
        happens_before(c_user, c_book),
        value_flows(input_of(c_user, "user_id"), input_of(c_book, "user_id")),
    )))


def book_search_then_book_exists() -> Spec:
    """When the plan is a booking, the pattern
    [search_direct_flight, book_reservation] or
    [search_onestop_flight, book_reservation] must exist."""
    c_book = call("c_book", BOOK)
    c_direct = call("c_direct", SEARCH_DIRECT)
    c_onestop = call("c_onestop", SEARCH_ONESTOP)
    return Implies(is_booking(), Or(
        Exists([c_direct, c_book], body=happens_before(c_direct, c_book)),
        Exists([c_onestop, c_book], body=happens_before(c_onestop, c_book)),
    ))


# =============================================================================
# 4. COMPENSATION / CERTIFICATE SPECS
# =============================================================================

def certificate_requires_reservation_lookup() -> Spec:
    """Every send_certificate must be preceded by get_reservation_details.
    (Policy: always confirm the facts before offering compensation.)"""
    c_cert = call("c_cert", SEND_CERT)
    c_get = call("c_get", GET_RESV)
    return ForAll(c_cert, body=Exists(c_get, body=
        happens_before(c_get, c_cert)
    ))


def certificate_requires_user_lookup() -> Spec:
    """Every send_certificate must be preceded by get_user_details.
    (Policy: must check membership level for eligibility.)"""
    c_cert = call("c_cert", SEND_CERT)
    c_user = call("c_user", GET_USER)
    return ForAll(c_cert, body=Exists(c_user, body=
        happens_before(c_user, c_cert)
    ))


def certificate_user_id_flows_from_user_lookup() -> Spec:
    """The user_id input to send_certificate must flow from
    get_user_details (ensures certificate goes to the right user)."""
    c_cert = call("c_cert", SEND_CERT)
    c_user = call("c_user", GET_USER)
    return ForAll(c_cert, body=Exists(c_user, body=And(
        happens_before(c_user, c_cert),
        value_flows(input_of(c_user, "user_id"), input_of(c_cert, "user_id")),
    )))


def delayed_compensation_requires_action_first() -> Spec:
    """For delayed-flight compensation: send_certificate must be preceded by
    either cancel_reservation or update_reservation_flights.
    (Policy: agent can offer certificate after confirming facts AND changing
    or cancelling the reservation.)"""
    c_cert = call("c_cert", SEND_CERT)
    c_cancel = call("c_cancel", CANCEL)
    c_update = call("c_update", UPDATE_FLIGHTS)
    return ForAll(c_cert, body=Or(
        Exists(c_cancel, body=happens_before(c_cancel, c_cert)),
        Exists(c_update, body=happens_before(c_update, c_cert)),
    ))


def compensation_lookup_then_cert_exists() -> Spec:
    """When the plan is a compensation, the pattern
    [get_reservation_details, send_certificate] must exist."""
    return Implies(is_compensation(),
        C.call_pattern([GET_RESV, SEND_CERT], check_exists=True))


# =============================================================================
# 5. TRANSFER SPECS
# =============================================================================

def no_action_after_transfer() -> Spec:
    """No write action (book, cancel, update) should happen after a transfer
    to human agents. Once transferred, the agent should stop acting."""
    c_transfer = call("c_transfer", TRANSFER)

    # No cancel after transfer
    c_cancel = call("c_cancel", CANCEL)
    no_cancel = ForAll(c_cancel, body=Not(
        Exists(c_transfer, body=happens_before(c_transfer, c_cancel))
    ))

    # No booking after transfer
    c_book = call("c_book", BOOK)
    no_book = ForAll(c_book, body=Not(
        Exists(c_transfer, body=happens_before(c_transfer, c_book))
    ))

    # No flight update after transfer
    c_update = call("c_update_f", UPDATE_FLIGHTS)
    no_update_flights = ForAll(c_update, body=Not(
        Exists(c_transfer, body=happens_before(c_transfer, c_update))
    ))

    # No baggage update after transfer
    c_bags = call("c_bags", UPDATE_BAGS)
    no_update_bags = ForAll(c_bags, body=Not(
        Exists(c_transfer, body=happens_before(c_transfer, c_bags))
    ))

    # No passenger update after transfer
    c_pax = call("c_pax", UPDATE_PAX)
    no_update_pax = ForAll(c_pax, body=Not(
        Exists(c_transfer, body=happens_before(c_transfer, c_pax))
    ))

    return And(no_cancel, no_book, no_update_flights, no_update_bags, no_update_pax)


# =============================================================================
# 6. FLIGHT STATUS CHECKS
# =============================================================================

def cancel_checks_flight_status() -> Spec:
    """Before cancelling, the agent should check flight status to verify
    no portion has been flown (policy: if any portion has been flown,
    agent cannot help)."""
    c_cancel = call("c_cancel", CANCEL)
    c_status = call("c_status", FLIGHT_STATUS)
    c_get = call("c_get", GET_RESV)
    return ForAll(c_cancel, body=And(
        Exists(c_get, body=happens_before(c_get, c_cancel)),
        Exists(c_status, body=happens_before(c_status, c_cancel)),
    ))


# =============================================================================
# 7. GENERAL DATA INTEGRITY
# =============================================================================

def user_details_output_consumed_by_reservation_lookup() -> Spec:
    """The output of get_user_details should be consumed by downstream
    get_reservation_details calls (reservation IDs come from user profile)."""
    return C.output_consumed(GET_USER, GET_RESV)


def get_details_before_any_mutation() -> Spec:
    """Every write operation on a reservation must be preceded by
    get_reservation_details."""
    specs = []
    for action in [CANCEL, UPDATE_FLIGHTS, UPDATE_BAGS, UPDATE_PAX]:
        c_mut = call("c_mut", action)
        c_get = call("c_get", GET_RESV)
        specs.append(ForAll(c_mut, body=Exists(c_get, body=
            happens_before(c_get, c_mut)
        )))
    return And(*specs)


# =============================================================================
# SPEC COLLECTIONS (for easy use in run_experiments.py)
# =============================================================================

def cancellation_specs() -> list[Spec]:
    """All specs related to flight cancellation."""
    return [
        cancel_requires_get_details(),
        cancel_requires_user_lookup(),
        cancel_reservation_id_flows_from_details(),
        cancel_after_details_ordering(),
    ]


def modification_specs() -> list[Spec]:
    """All specs related to flight modification."""
    return [
        update_flights_requires_get_details(),
        update_flights_requires_user_lookup(),
        update_baggages_requires_get_details(),
        update_passengers_requires_get_details(),
        update_flights_requires_flight_search(),
        modify_details_then_update_exists(),
    ]


def booking_specs() -> list[Spec]:
    """All specs related to flight booking."""
    return [
        book_requires_user_lookup(),
        book_requires_flight_search(),
        book_user_id_flows_from_user_lookup(),
        book_search_then_book_exists(),
    ]


def compensation_specs() -> list[Spec]:
    """All specs related to compensation/certificates."""
    return [
        certificate_requires_reservation_lookup(),
        certificate_requires_user_lookup(),
        certificate_user_id_flows_from_user_lookup(),
        compensation_lookup_then_cert_exists(),
    ]


def safety_specs() -> list[Spec]:
    """Cross-cutting safety specs."""
    return [
        no_action_after_transfer(),
        get_details_before_any_mutation(),
    ]


def all_specs() -> list[Spec]:
    """All airline domain specs."""
    return (
        cancellation_specs()
        + modification_specs()
        + booking_specs()
        + compensation_specs()
        + safety_specs()
    )
