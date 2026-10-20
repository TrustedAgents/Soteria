"""Application-owned reusable observation plans; no benchmark task answers."""

from soteria.authoring import parse_plan

from .catalog import TOOL_MAP

INSPECT_SOURCE = """def inspect(reservation_id: str) -> bool:
    r = tool("airline.get_reservation_details", reservation_id=reservation_id)
    if len(r.flights) > 0:
        unflown = tool("airline.check_no_flown", flights=r.flights)
        uncancelled = tool("airline.check_no_cancelled", flights=r.flights)
    age = tool("airline.hours_difference", date_from=r.created_at, date_to="2024-05-15T15:00:00")
    return True
"""
INSPECT = parse_plan(INSPECT_SOURCE, plan_id="airline.inspect_reservation", tools=TOOL_MAP).plan
SEARCH_SOURCE = """def search(origin: str, destination: str, date: str) -> bool:
    assert origin != destination
    direct = tool("airline.search_direct_flight", origin=origin, destination=destination, date=date)
    connecting = tool("airline.search_onestop_flight", origin=origin, destination=destination, date=date)
    return True
"""
SEARCH = parse_plan(SEARCH_SOURCE, plan_id="airline.search_route", tools=TOOL_MAP).plan


class AirlinePlans:
    namespace, version, types = "tau2.airline.plans", "1", ()
    plans = (INSPECT, SEARCH)
