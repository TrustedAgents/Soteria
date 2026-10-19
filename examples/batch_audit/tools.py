from soteria import Effects, Primitive, RecordType, ToolContract, ToolDefinition, TypeDefinition
from soteria.authoring import parse_expression

from .model import ITEM

INPUT = RecordType((("item", ITEM), ("occurrence", Primitive.INT)))
REPORT = RecordType(
    (("approved", Primitive.BOOL), ("item_id", Primitive.STRING), ("details", Primitive.STRING))
)
INSPECT = ToolDefinition(
    "audit.inspect",
    INPUT,
    REPORT,
    ToolContract(
        requires=parse_expression("args.occurrence >= 0", {"args": INPUT}),
        ensures=parse_expression(
            "result.item_id == args.item.id", {"args": INPUT, "result": REPORT}
        ),
    ),
    Effects((), ()),
    "Inspect one selected document occurrence",
)


class AuditTools:
    namespace, version = "audit.tools", "1"
    types = (TypeDefinition("audit.item", ITEM),)
    tools = (INSPECT,)
