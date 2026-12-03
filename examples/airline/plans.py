from dataclasses import replace

from soteria.authoring import effect_schema, parse_expression, parse_plan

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
# A caller sees the lookup only through this contract. The return contract says
# that the record is for the requested reservation. The effect clause says that the
# record is the result of a lookup, which is what the eligibility rule asks of a
# caller that cancels afterwards.
INSPECT = replace(
    INSPECT,
    contract=replace(
        INSPECT.contract,
        ensures=parse_expression(
            "result.reservation == args.reservation",
            {"args": INSPECT.parameters, "result": INSPECT.result},
        ),
        effect=parse_expression(
            "any(seen.args.reservation == args.reservation and seen.result == result "
            'for seen in added.results["airline.lookup"])',
            effect_schema(TOOLS, INSPECT.parameters, INSPECT.result),
        ),
    ),
)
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
