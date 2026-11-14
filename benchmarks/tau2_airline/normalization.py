"""Lossless policy projections; full native values are retained separately."""

import json
import math
from datetime import date, datetime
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


def observed_itinerary(rows):
    """Project actual native segments without fabricating dates or endpoints."""
    if not rows:
        raise ValueError("An observed itinerary needs at least one segment")
    segments = [
        dict(
            position=index,
            **{key: row[key] for key in ("flight_number", "date", "origin", "destination")},
        )
        for index, row in enumerate(rows)
    ]
    seen = set()
    previous = None
    for segment in segments:
        actual_date = date.fromisoformat(segment["date"])
        if actual_date.isoformat() != segment["date"]:
            raise ValueError("Native flight dates must be canonical ISO dates")
        identity = (segment["flight_number"], segment["date"])
        if identity in seen or segment["origin"] == segment["destination"]:
            raise ValueError("Invalid duplicate or zero-length flight segment")
        seen.add(identity)
        if previous is not None and (
            previous["destination"] != segment["origin"] or previous["date"] > segment["date"]
        ):
            raise ValueError("Native itinerary segments are disconnected or out of date order")
        previous = segment
    return dict(
        origin=segments[0]["origin"],
        destination=segments[-1]["destination"],
        start_day=date.fromisoformat(segments[0]["date"]).toordinal(),
        end_day=date.fromisoformat(segments[-1]["date"]).toordinal(),
        flights=flight_infos(segments),
        segments=segments,
    )


def reservation_itineraries(value):
    rows = value["flights"]
    if len({(s["flight_number"], s["date"]) for s in rows}) != len(rows):
        raise ValueError("Native reservation contains a duplicate dated flight")
    if not rows or rows[0]["origin"] != value["origin"]:
        raise ValueError("Native reservation segments do not start at its origin")
    outbound_end = next(
        (index + 1 for index, row in enumerate(rows) if row["destination"] == value["destination"]),
        None,
    )
    if outbound_end is None:
        raise ValueError("Native reservation never reaches its destination")
    outbound = observed_itinerary(rows[:outbound_end])
    if value["flight_type"] == "one_way":
        if outbound_end != len(rows):
            raise ValueError("A one-way reservation contains extra flight segments")
        return [outbound]
    if value["flight_type"] != "round_trip":
        raise ValueError("Unknown native reservation trip type")
    inbound = observed_itinerary(rows[outbound_end:])
    if (
        inbound["origin"] != value["destination"]
        or inbound["destination"] != value["origin"]
        or rows[outbound_end]["date"] < rows[outbound_end - 1]["date"]
    ):
        raise ValueError("Native reservation return leg does not preserve its route")
    return [outbound, inbound]


def arguments(name, value):
    normalized = freeze(value)
    if not conforms(normalized, TOOLS[name].parameters):
        raise ValueError(f"Arguments do not match the exact schema for {name}")
    return normalized


def result(name, args, value):
    value = native_data(value)
    if TOOLS[name].result == RESERVATION:
        itineraries = reservation_itineraries(value)
        value = {key: value.get(key) for key, _ in RESERVATION.fields}
        value["itineraries"] = itineraries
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
        itineraries = []
        for itinerary in value:
            segments = [itinerary] if name == "search_direct_flight" else itinerary
            if len(segments) != (1 if name == "search_direct_flight" else 2):
                raise ValueError("Native search returned the wrong number of itinerary segments")
            itineraries.append(observed_itinerary(segments))
        value = {"itineraries": itineraries}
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
