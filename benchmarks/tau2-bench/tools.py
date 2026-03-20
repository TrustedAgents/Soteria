from tau2.domains.airline.tools import *
from tau2.environment.toolkit import TOOL_ATTR, TOOL_TYPE_ATTR
import anchor
from anchor.utils.compile import ToolRegistry, tool_def_from_callable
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
        "post": "true",
    },
    "search_onestop_flight": {
        "pre": (
            "origin != ''"
            " AND destination != ''"
            " AND date != ''"
            " AND origin != destination"
        ),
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
        "post": "true",
    },
    "calculate": {
        "pre": "expression != ''",
        "post": "true",
    },
    "transfer_to_human_agents": {
        "pre": "summary != ''",
        "post": "true",
    },
    "list_all_airports": {
        "pre": "true",
        "post": "true",
    },
    "get_flight_status": {
        "pre": "flight_number != '' AND date != ''",
        "post": "true",
    },
}


def setup_airline_tools(tool_registry: ToolRegistry):
    from tau2.domains.airline.utils import AIRLINE_DB_PATH

    airline = AirlineTools(FlightDB.load(AIRLINE_DB_PATH))

    all_tools = [
        tool for tool in dir(airline) if hasattr(getattr(airline, tool), TOOL_ATTR)
    ]

    defs = {}
    for tool in all_tools:
        tool_fn = getattr(airline, tool)
        contract = AIRLINE_CONTRACTS.get(tool, {})
        tool_def = tool_def_from_callable(
            tool_fn,
            tool_registry,
            pre=contract.get("pre"),
            post=contract.get("post"),
        )
        defs[tool] = tool_def
    return defs
