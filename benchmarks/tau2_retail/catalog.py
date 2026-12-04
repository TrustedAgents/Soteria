"""Application-owned schemas and contracts of the retail tools.

The contracts are the prototype's (``retail_tools.py``). Results are projections
of the native values: money is exact integer cents, a user's payment methods and
a product's variants are sequences, and option dictionaries are left out because
no specification reads them.
"""

from soteria import Effects, Primitive, RecordType, SequenceType, ToolContract, ToolDefinition
from soteria.agent.evidence import RecordReference
from soteria.authoring import parse_expression

S, N, B = Primitive.STRING, Primitive.INT, Primitive.BOOL


def record(**fields):
    return RecordType(tuple(fields.items()))


IDS = SequenceType(S)
ADDRESS = record(address1=S, address2=S, city=S, state=S, country=S, zip=S)
# balance_cents is the gift card's balance, and 0 for every other source.
METHOD = record(payment_method_id=S, source=S, balance_cents=N)
USER = record(
    user_id=S,
    first_name=S,
    last_name=S,
    email=S,
    address=ADDRESS,
    payment_methods=SequenceType(METHOD),
    orders=IDS,
)
ITEM = record(item_id=S, product_id=S, name=S, price_cents=N)
PAYMENT = record(transaction_type=S, amount_cents=N, payment_method_id=S)
ORDER = record(
    order_id=S,
    user_id=S,
    status=S,
    address=ADDRESS,
    items=SequenceType(ITEM),
    payment_history=SequenceType(PAYMENT),
)
VARIANT = record(item_id=S, available=B, price_cents=N)
PRODUCT = record(product_id=S, name=S, variants=SequenceType(VARIANT))
PRODUCT_TYPES = SequenceType(record(name=S, product_id=S))


def define(
    name, parameters, result, requires="True", ensures="True", *, writes=False, description=""
):
    return ToolDefinition(
        "retail." + name,
        parameters,
        result,
        ToolContract(
            parse_expression(requires, {"args": parameters}),
            parse_expression(ensures, {"args": parameters, "result": result}),
        ),
        Effects(("retail",), ("retail",) if writes else ()),
        description,
    )


SAME_ORDER = "result.order_id == args.order_id"
SAME_USER = "result.user_id == args.user_id"
CHANGES = "len(args.item_ids) >= 1 and len(args.new_item_ids) >= 1 and len(args.item_ids) == len(args.new_item_ids)"
NEW_ADDRESS = dict(address1=S, address2=S, city=S, state=S, country=S, zip=S)
TOOL_LIST = (
    define("find_user_id_by_email", record(email=S), S, ensures="result != ''"),
    define(
        "find_user_id_by_name_zip",
        record(first_name=S, last_name=S, zip=S),
        S,
        ensures="result != ''",
    ),
    define("get_user_details", record(user_id=S), USER, ensures=SAME_USER),
    define("get_order_details", record(order_id=S), ORDER, ensures=SAME_ORDER),
    define(
        "get_product_details",
        record(product_id=S),
        PRODUCT,
        ensures="result.product_id == args.product_id",
    ),
    define("get_item_details", record(item_id=S), VARIANT, ensures="result.item_id == args.item_id"),
    define("list_all_product_types", record(), PRODUCT_TYPES),
    define("calculate", record(expression=S), S),
    define("transfer_to_human_agents", record(summary=S), S),
    define(
        "cancel_pending_order",
        record(order_id=S, reason=S),
        ORDER,
        "args.reason == 'no longer needed' or args.reason == 'ordered by mistake'",
        SAME_ORDER + " and result.status == 'cancelled'",
        writes=True,
    ),
    define(
        "modify_pending_order_address",
        record(order_id=S, **NEW_ADDRESS),
        ORDER,
        ensures=SAME_ORDER,
        writes=True,
    ),
    define(
        "modify_pending_order_items",
        record(order_id=S, item_ids=IDS, new_item_ids=IDS, payment_method_id=S),
        ORDER,
        CHANGES,
        SAME_ORDER + " and result.status == 'pending (item modified)'",
        writes=True,
    ),
    define(
        "modify_pending_order_payment",
        record(order_id=S, payment_method_id=S),
        ORDER,
        ensures=SAME_ORDER,
        writes=True,
    ),
    define(
        "modify_user_address",
        record(user_id=S, **NEW_ADDRESS),
        USER,
        ensures=SAME_USER,
        writes=True,
    ),
    define(
        "return_delivered_order_items",
        record(order_id=S, item_ids=IDS, payment_method_id=S),
        ORDER,
        "len(args.item_ids) >= 1",
        SAME_ORDER + " and result.status == 'return requested'",
        writes=True,
    ),
    define(
        "exchange_delivered_order_items",
        record(order_id=S, item_ids=IDS, new_item_ids=IDS, payment_method_id=S),
        ORDER,
        CHANGES,
        SAME_ORDER + " and result.status == 'exchange requested'",
        writes=True,
    ),
)
TOOL_MAP = {tool.id: tool for tool in TOOL_LIST}
TOOLS = {tool.id.removeprefix("retail."): tool for tool in TOOL_LIST}
WRITES = frozenset(name for name, tool in TOOLS.items() if tool.effects.writes)
# Records a result names by identifier, and the read that fetches each: the
# planner is shown which of them it has not read yet.
REFERENCES = (
    RecordReference("retail.find_user_id_by_email", (), "retail.get_user_details", "user_id"),
    RecordReference("retail.find_user_id_by_name_zip", (), "retail.get_user_details", "user_id"),
    RecordReference(
        "retail.get_user_details", ("orders", "*"), "retail.get_order_details", "order_id"
    ),
)


class RetailCatalog:
    namespace, version, types = "tau2.retail.tools", "1", ()
    tools = TOOL_LIST
