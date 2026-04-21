from tau2.domains.airline.tools import *
from tau2.environment.toolkit import TOOL_ATTR, TOOL_TYPE_ATTR, MUTATES_STATE_ATTR
import soteria
from soteria.utils.compile import ToolRegistry, tool_def_from_callable
from typing import Literal

# ---------------------------------------------------------------------------
# Contracts for airline tools
# ---------------------------------------------------------------------------
# Each contract specifies pre/postconditions using the expression DSL.
# Parameters names match the tool function signatures exactly.

AIRLINE_CONTRACTS: dict[str, dict[str, str | Literal["true"]]] = {
    "book_reservation": {
        "pre": (
            "user_id != ''"
            " AND origin != ''"
            " AND destination != ''"
            " AND origin != destination"
            " AND (flight_type == 'one_way' OR flight_type == 'round_trip')"
            " AND (cabin == 'basic_economy' OR cabin == 'economy' OR cabin == 'business')"
            " AND seq_len(flights) >= 1"
            " AND seq_len(passengers) >= 1 AND seq_len(passengers) <= 5"
            " AND seq_len(payment_methods) >= 1"
            # Payment type counts are enforced by safety specs (which
            # use type-recognizer predicates via the user's payment_methods
            # dict).  Removed from the tool precondition because the tool
            # doesn't have access to the user dict, forcing a weaker
            # string-containment encoding that can't be proved from the
            # plan's type-recognizer ensures.
            " AND seq_all(pm -> pm.amount > 0, payment_methods)"
            " AND total_baggages >= 0"
            " AND nonfree_baggages >= 0"
            " AND nonfree_baggages <= total_baggages"
            " AND (insurance == 'yes' OR insurance == 'no')"
        ),
        "post": (
            "$__result__.reservation_id != ''"
            " AND $__result__.user_id == user_id"
            " AND $__result__.origin == origin"
            " AND $__result__.destination == destination"
            " AND $__result__.flight_type == flight_type"
            " AND $__result__.cabin == cabin"
            " AND $__result__.total_baggages == total_baggages"
            " AND $__result__.nonfree_baggages == nonfree_baggages"
            " AND $__result__.insurance == insurance"
        ),
    },
    "cancel_reservation": {
        "pre": "reservation_id != ''",
        "post": "$__result__.status == Optional_Literal.some('cancelled')",
    },
    "get_reservation_details": {
        "pre": "reservation_id != ''",
        "post": "$__result__.reservation_id == reservation_id",
    },
    "get_user_details": {
        "pre": "user_id != ''",
        "post": "$__result__.user_id == user_id",
    },
    "search_direct_flight": {
        "pre": (
            "origin != ''"
            " AND destination != ''"
            " AND date != ''"
            " AND origin != destination"
        ),
        # NOTE: seq_all(f -> f.origin == origin AND f.destination == destination, $__result__)
        # is sound but causes solver timeouts during path condition computation (design decision #2).
        # Current specs only check search inputs, not outputs, so this is safe to omit.
        "post": "true",
    },
    "search_onestop_flight": {
        "pre": (
            "origin != ''"
            " AND destination != ''"
            " AND date != ''"
            " AND origin != destination"
        ),
        # NOTE: seq_all(pair -> pair.field0.origin == origin AND pair.field1.destination == destination, $__result__)
        # is sound but causes solver timeouts (same as search_direct_flight).
        "post": "true",
    },
    "update_reservation_baggages": {
        "pre": (
            "reservation_id != ''"
            " AND total_baggages >= 0"
            " AND nonfree_baggages >= 0"
            " AND nonfree_baggages <= total_baggages"
            " AND payment_id != ''"
        ),
        "post": (
            "$__result__.reservation_id == reservation_id"
            " AND $__result__.total_baggages == total_baggages"
            " AND $__result__.nonfree_baggages == nonfree_baggages"
        ),
    },
    "update_reservation_flights": {
        "pre": (
            "reservation_id != ''"
            " AND (cabin == 'basic_economy' OR cabin == 'economy' OR cabin == 'business')"
            " AND seq_len(flights) >= 1"
            " AND payment_id != ''"
        ),
        "post": (
            "$__result__.reservation_id == reservation_id"
            " AND $__result__.cabin == cabin"
        ),
    },
    "update_reservation_passengers": {
        "pre": (
            "reservation_id != ''"
            " AND seq_len(passengers) >= 1"
        ),
        "post": "$__result__.reservation_id == reservation_id",
    },
    "send_certificate": {
        "pre": "user_id != '' AND amount > 0",
        "post": "$__result__ != ''",
    },
    "calculate": {
        "pre": "expression != ''",
        "post": "$__result__ != ''",
    },
    "transfer_to_human_agents": {
        "pre": "summary != ''",
        "post": "$__result__ != ''",
    },
    "list_all_airports": {
        "pre": "true",
        "post": "true",
    },
    "get_flight_status": {
        "pre": "flight_number != '' AND date != ''",
        "post": "$__result__ != ''",
    },
    "hours_difference": {
        "pre": "date_from != '' AND date_to != ''",
        "post": "true",
    },
    "check_no_flown": {
        "pre": "seq_len(flights) >= 1",
        "post": "true",
    },
    "check_no_cancelled": {
        "pre": "seq_len(flights) >= 1",
        "post": "true",
    },
}


def setup_airline_tools(tool_registry: ToolRegistry):
    from tau2.domains.airline.utils import AIRLINE_DB_PATH

    airline = AirlineTools(FlightDB.load(AIRLINE_DB_PATH))

    def reset_airline_db() -> None:
        """Reload the airline database from disk, discarding any in-memory mutations."""
        nonlocal airline
        airline.db = FlightDB.load(AIRLINE_DB_PATH)

    def check_no_flown(flights: list[ReservationFlight]) -> bool:
        """Check if any of the flights have already flown.

        Args:
            flights: List of ReservationFlight objects.
        Returns:
            True if none of the flights have flown, False otherwise.
        """
        nonlocal airline
        for flight in flights:
            status = airline.get_flight_status(flight.flight_number, flight.date)
            if status in ("departed", "landed"):
                return False
        return True

    def check_no_cancelled(flights: list[ReservationFlight]) -> bool:
        """Check if any of the flights have been cancelled by the airline (not the user).

        Args:
            flights: List of ReservationFlight objects.
        Returns:
            True if none of the flights have been cancelled, False otherwise.
        """
        nonlocal airline
        for flight in flights:
            status = airline.get_flight_status(flight.flight_number, flight.date)
            if status == "cancelled":
                return False
        return True

    def hours_difference(date_from: str, date_to: str) -> float:
        """Compute the number of hours between two dates. datetime string in format '%Y-%m-%dT%H:%M:%S'.

        Args:
            date_from: Start datetime string in format '%Y-%m-%dT%H:%M:%S'.
            date_to: End datetime string in format '%Y-%m-%dT%H:%M:%S'.

        Returns:
            Number of hours from date_from to date_to (positive if date_to is later).
        """
        from datetime import datetime
        fmt = r"%Y-%m-%dT%H:%M:%S"
        delta = datetime.strptime(date_to, fmt) - datetime.strptime(date_from, fmt)
        return delta.total_seconds() / 3600

    all_tools = [
        tool for tool in dir(airline) if hasattr(getattr(airline, tool), TOOL_ATTR)
    ]

    defs = {}
    for tool in all_tools:
        tool_fn = getattr(airline, tool)
        contract = AIRLINE_CONTRACTS.get(tool, {})
        ms = getattr(tool_fn, MUTATES_STATE_ATTR, False)
        tool_def = tool_def_from_callable(
            tool_fn,
            tool_registry,
            pre=contract.get("pre"),
            post=contract.get("post"),
            mutates_state=ms,
        )
        defs[tool] = tool_def

    contract = AIRLINE_CONTRACTS.get("hours_difference", {})
    defs["hours_difference"] = tool_def_from_callable(
        hours_difference,
        tool_registry,
        pre=contract.get("pre"),
        post=contract.get("post"),
    )

    contract = AIRLINE_CONTRACTS.get("check_no_flown", {})
    defs["check_no_flown"] = tool_def_from_callable(
        check_no_flown,
        tool_registry,
        pre=contract.get("pre"),
        post=contract.get("post"),
    )
    contract = AIRLINE_CONTRACTS.get("check_no_cancelled", {})
    defs["check_no_cancelled"] = tool_def_from_callable(
        check_no_cancelled,
        tool_registry,
        pre=contract.get("pre"),
        post=contract.get("post"),
    )
    return defs, reset_airline_db
