from soteria import Effects, Primitive, RecordType, ToolContract, ToolDefinition
from soteria.authoring import parse_expression

INPUT = RecordType((("reservation", Primitive.STRING),))
RESERVATION = RecordType((("reservation", Primitive.STRING), ("cancellable", Primitive.BOOL)))
LOOKUP = ToolDefinition(
    "airline.lookup",
    INPUT,
    RESERVATION,
    ToolContract(
        ensures=parse_expression(
            "result.reservation == args.reservation", {"args": INPUT, "result": RESERVATION}
        )
    ),
    Effects(("reservations",), ()),
)
CANCEL = ToolDefinition(
    "airline.cancel",
    INPUT,
    Primitive.BOOL,
    ToolContract(ensures=parse_expression("result", {"result": Primitive.BOOL})),
    Effects(("reservations",), ("reservations",)),
)


class AirlineTools:
    namespace, version, types = "airline.tools", "1", ()
    tools = (LOOKUP, CANCEL)
