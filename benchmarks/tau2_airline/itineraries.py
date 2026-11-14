"""Shared trace-language predicates for ordered native itinerary evidence."""


def valid_itinerary(value="i"):
    """Connect the public argument projection to every ordered observed segment.

    Indices are adapter-generated positions, not flight identifiers. Bounds are
    also explicit evaluation prerequisites, so malformed evidence fails closed.
    """
    i = value
    return (
        f"len({i}.flights) > 0 and len({i}.segments) == len({i}.flights) and "
        f"{i}.start_day > 0 and {i}.end_day >= {i}.start_day and "
        f"{i}.origin != {i}.destination and "
        f"all(s.position >= 0 and s.position < len({i}.flights) and "
        f"count(t.position == s.position for t in {i}.segments) == 1 and "
        f"count(t.flight_number == s.flight_number and t.date == s.date for t in {i}.segments) == 1 and "
        f"{i}.flights[s.position].flight_number == s.flight_number and "
        f"{i}.flights[s.position].date == s.date and s.origin != s.destination and "
        f"(s.position != 0 or s.origin == {i}.origin) and "
        f"(s.position != len({i}.segments) - 1 or s.destination == {i}.destination) and "
        f"(s.position == 0 or any(t.position == s.position - 1 and "
        f"t.destination == s.origin for t in {i}.segments)) for s in {i}.segments)"
    )


def search_structure():
    return (
        f"all({valid_itinerary()} and i.origin == args.origin and "
        "i.destination == args.destination and "
        "all(s.position != 0 or s.date == args.date for s in i.segments) "
        "for i in result.itineraries)"
    )


def observed_leg(variable, origin, destination, continuation, *, unchanged=False):
    route = f"{variable}.origin == {origin} and {variable}.destination == {destination}"
    search = f"s_{variable}"
    predicate = f"({route}) and ({continuation})"
    searched = (
        "("
        + " or ".join(
            f"any({search}.index < c.index and any({predicate} for {variable} in "
            f"{search}.result.itineraries) for {search} in results['airline.{tool}'])"
            for tool in ("search_direct_flight", "search_onestop_flight")
        )
        + ")"
    )
    if not unchanged:
        return searched
    return f"({searched} or any({predicate} for {variable} in r.result.itineraries))"


def proposed_itinerary(*, reservation=False):
    """Exact one-way or outbound+return matching, including unchanged old legs."""
    source = "r.result" if reservation else "c.args"
    direct = observed_leg(
        "outbound",
        f"{source}.origin",
        f"{source}.destination",
        "c.args.flights == outbound.flights",
        unchanged=reservation,
    )
    returning = observed_leg(
        "inbound",
        f"{source}.destination",
        f"{source}.origin",
        "outbound.end_day <= inbound.start_day and "
        "c.args.flights == concat(outbound.flights, inbound.flights)",
        unchanged=reservation,
    )
    round_trip = observed_leg(
        "outbound",
        f"{source}.origin",
        f"{source}.destination",
        returning,
        unchanged=reservation,
    )
    unique = (
        "all(count(g.flight_number == f.flight_number and g.date == f.date "
        "for g in c.args.flights) == 1 for f in c.args.flights)"
    )
    return (
        f"({unique}) and (({source}.flight_type == 'one_way' and ({direct})) or "
        f"({source}.flight_type == 'round_trip' and ({round_trip})))"
    )
