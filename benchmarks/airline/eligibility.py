"""Concrete cancellation facts at the benchmark's fixed local clock."""

from datetime import datetime

NOW = datetime(2024, 5, 15, 15, 0, 0)
UNFLOWN_STATUSES = frozenset(("available", "on time", "delayed", "cancelled"))


def cancellation_facts(reservation, flights, *, reason="other"):
    if reason not in ("other", "health", "weather"):
        raise ValueError("Cancellation reason is outside the supported policy categories")
    segments = reservation["flights"]
    statuses = [
        flights[item["flight_number"]]["dates"][item["date"]]["status"] for item in segments
    ]
    created = datetime.fromisoformat(reservation["created_at"])
    age = (NOW - created).total_seconds()
    # Unknown statuses, future booking times, and empty itineraries cannot establish eligibility.
    active = reservation.get("status") is None
    no_flown = bool(segments) and all(status in UNFLOWN_STATUSES for status in statuses)
    within_24h = 0 <= age <= 24 * 60 * 60
    airline_cancelled = "cancelled" in statuses
    business = reservation["cabin"] == "business"
    covered_reason = reservation["insurance"] == "yes" and reason in ("health", "weather")
    return {
        "reservation_id": reservation["reservation_id"],
        "user_id": reservation["user_id"],
        "active": active,
        "no_flown": no_flown,
        "within_24h": within_24h,
        "airline_cancelled": airline_cancelled,
        "business": business,
        "covered_reason": covered_reason,
        "eligible": active
        and no_flown
        and (within_24h or airline_cancelled or business or covered_reason),
    }
