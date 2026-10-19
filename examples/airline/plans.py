from soteria.authoring import parse_plan

from .tools import CANCEL, LOOKUP, RESERVATION

TOOLS = {tool.id: tool for tool in (LOOKUP, CANCEL)}
INSPECT = parse_plan(
    """def inspect(reservation: str) -> Reservation:
    record = tool("airline.lookup", reservation=reservation)
    return record
""",
    plan_id="airline.inspect",
    tools=TOOLS,
    types={"Reservation": RESERVATION},
).plan
CANCELLATION = parse_plan(
    """def cancel(reservation: str) -> bool:
    record = invoke("airline.inspect", reservation=reservation)
    if record.cancellable:
        cancelled = tool("airline.cancel", reservation=record.reservation)
        return cancelled
    else:
        halt()
""",
    plan_id="airline.cancellation",
    tools=TOOLS,
    plans={INSPECT.id: INSPECT},
).plan


class AirlinePlans:
    namespace, version, types = "airline.plans", "1", ()
    plans = (INSPECT, CANCELLATION)
