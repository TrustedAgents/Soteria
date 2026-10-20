"""Lossless policy projections; full native values are retained separately."""

import json
import math
from datetime import datetime
from decimal import Decimal

from soteria.language.types import conforms
from soteria.language.values import freeze, thaw

from .catalog import RESERVATION, TOOLS, B, S


def decode_response(name, content, *, error=False):
    """Decode native Environment.to_json_str without changing string tool values.

    τ² serializes standalone bool/number results as JSON strings, while native
    string results (including calculate's numeric text) are returned verbatim.
    """
    if error or TOOLS[name].result == S:
        return content
    value = json.loads(content)
    if TOOLS[name].result == B and type(value) is str:
        if value not in ("True", "False"):
            raise ValueError("Invalid native boolean encoding")
        value = value == "True"
    if name == "hours_difference":
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Invalid native time interval")
    return value


def cents(value):
    amount = Decimal(str(value)) * 100
    if not amount.is_finite() or amount != amount.to_integral_value():
        raise ValueError("Payment balance is not an exact finite cent amount")
    return int(amount)


def native_data(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        return [native_data(item) for item in value]
    if isinstance(value, dict):
        return {key: native_data(item) for key, item in value.items()}
    return value


def flight_infos(rows):
    return [{key: row[key] for key in ("flight_number", "date")} for row in rows]


def arguments(name, value):
    normalized = freeze(value)
    if not conforms(normalized, TOOLS[name].parameters):
        raise ValueError(f"Arguments do not match the exact schema for {name}")
    return normalized


def result(name, args, value):
    value = native_data(value)
    if TOOLS[name].result == RESERVATION:
        value = {key: value.get(key) for key, _ in RESERVATION.fields}
        value["flights"] = flight_infos(value["flights"])
        value["status"] = value["status"] or ""
    elif name == "get_user_details":
        value = {
            "user_id": value["user_id"],
            "membership": value["membership"],
            "reservations": value["reservations"],
            "payment_methods": [
                {
                    "payment_id": key,
                    "source": method["source"],
                    "balance_cents": cents(method.get("amount", 0)),
                }
                for key, method in sorted(value["payment_methods"].items())
            ],
        }
    elif name.startswith("search_"):
        routes, flights = [], []
        for itinerary in value:
            segments = [itinerary] if name == "search_direct_flight" else itinerary
            routes.append(
                {"origin": segments[0]["origin"], "destination": segments[-1]["destination"]}
            )
            flights.extend(
                {"flight_number": segment["flight_number"], "date": args["date"]}
                for segment in segments
            )
        value = {"routes": routes, "flights": flights}
    elif name == "hours_difference":
        delta = datetime.fromisoformat(args["date_to"]) - datetime.fromisoformat(args["date_from"])
        if delta.microseconds:
            raise ValueError("Subsecond intervals are outside this adapter's exact representation")
        seconds = delta.days * 86400 + delta.seconds
        if value != seconds / 3600:
            raise ValueError("Native time helper disagrees with its exact interval")
        value = seconds
    normalized = freeze(value)
    if not conforms(normalized, TOOLS[name].result):
        raise ValueError(f"Native output does not match the policy projection for {name}")
    return normalized


def native_arguments(value):
    return thaw(value)
