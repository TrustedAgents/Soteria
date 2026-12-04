"""Reusable retail procedures; no benchmark task answers.

Each procedure replaces a sub-plan of the prototype (``plans/retail/*.plan``): it
authenticates the user by email, or else by name and zip code, reads what the
formal rules require to be fresh, tests the rules' conditions on those readings,
performs one write and returns its result. It halts when a condition does not
hold. Where the prototype asked a model to choose items or a payment method, the
caller passes the choice and the procedure checks it. Confirmation by the user
remains the caller's responsibility.

``modify_order_items`` and ``exchange_order`` change items of one product per
call, because they read that product themselves. An order's items can be
modified or exchanged only once, so a change across several products must be one
write: ``modify_order_items_N_products`` and ``exchange_order_N_products`` (N from
2 to 4) read each of the N products and make it.
"""

from dataclasses import replace
from textwrap import indent

from soteria.authoring import effect_schema, parse_expression, parse_plan

from .catalog import ORDER, TOOL_MAP, USER

TYPES = {"Order": ORDER, "User": USER}
IDENTITY = "email: str, first_name: str, last_name: str, zip: str"


def _source(name, parameters, result, body, *, refuses=True):
    """Authenticate by email, or else by name and zip code, then run the body.

    The body is written once and placed in both branches. One shared body after
    the two lookups also proves, but slower (6.2 s against 4.5 s to certify
    ``modify_order_items``): after a join the verifier no longer knows which
    identity lookup recorded the user and has to search for it. A body that can
    end without returning (``refuses``) halts there.
    """
    block = indent(body.strip("\n"), " " * 8) + ("\n        halt()" if refuses else "")
    return f"""def {name}({IDENTITY}, {parameters}) -> {result}:
    if email != "":
        user_id = tool("retail.find_user_id_by_email", email=email)
{block}
    if first_name != "" and last_name != "" and zip != "":
        user_id = tool("retail.find_user_id_by_name_zip", first_name=first_name, last_name=last_name, zip=zip)
{block}
    halt()
"""


def _order(status, body):
    """Read the order; continue only for the authenticated owner in this status."""
    return f"""o = tool("retail.get_order_details", order_id=order_id)
if o.status == "{status}":
    if o.user_id == user_id:
{indent(body.strip(chr(10)), " " * 8)}
"""


CANCEL_SOURCE = _source(
    "cancel_order",
    "order_id: str, reason: str",
    "Order",
    _order(
        "pending",
        """
if reason == "no longer needed" or reason == "ordered by mistake":
    cancelled = tool("retail.cancel_pending_order", order_id=order_id, reason=reason)
    return cancelled
""",
    ),
)
ADDRESS_FIELDS = "address1: str, address2: str, city: str, state: str, country: str, new_zip: str"
ADDRESS_ARGUMENTS = "address1=address1, address2=address2, city=city, state=state, country=country, zip=new_zip"
ORDER_ADDRESS_SOURCE = _source(
    "modify_order_address",
    "order_id: str, " + ADDRESS_FIELDS,
    "Order",
    _order(
        "pending",
        f"""
modified = tool("retail.modify_pending_order_address", order_id=order_id, {ADDRESS_ARGUMENTS})
return modified
""",
    ),
)
USER_ADDRESS_SOURCE = _source(
    "modify_user_address",
    ADDRESS_FIELDS,
    "User",
    f"""
modified = tool("retail.modify_user_address", user_id=user_id, {ADDRESS_ARGUMENTS})
return modified
""",
    refuses=False,
)
# A gift card must hold the order total; other sources have no balance to check.
PAYMENT_SOURCE = _source(
    "modify_order_payment",
    "order_id: str, payment_method_id: str",
    "Order",
    _order(
        "pending",
        """
if all(p.payment_method_id != payment_method_id for p in o.payment_history):
    u = tool("retail.get_user_details", user_id=user_id)
    if any(m.payment_method_id == payment_method_id and (m.source != "gift_card" or all(p.transaction_type != "payment" or m.balance_cents >= p.amount_cents for p in o.payment_history)) for m in u.payment_methods):
        modified = tool("retail.modify_pending_order_payment", order_id=order_id, payment_method_id=payment_method_id)
        return modified
""",
    ),
)
RETURN_SOURCE = _source(
    "return_order",
    "order_id: str, item_ids: list[str], payment_method_id: str",
    "Order",
    _order(
        "delivered",
        """
if len(item_ids) >= 1:
    if all(any(i.item_id == x for i in o.items) for x in item_ids):
        u = tool("retail.get_user_details", user_id=user_id)
        if any(m.payment_method_id == payment_method_id and m.source == "gift_card" for m in u.payment_methods):
            returned = tool("retail.return_delivered_order_items", order_id=order_id, item_ids=item_ids, payment_method_id=payment_method_id)
            return returned
        if any(p.payment_method_id == payment_method_id for p in o.payment_history):
            returned = tool("retail.return_delivered_order_items", order_id=order_id, item_ids=item_ids, payment_method_id=payment_method_id)
            return returned
""",
    ),
)


def _item_change(name, status, tool):
    return _source(
        name,
        "order_id: str, product_id: str, item_ids: list[str], new_item_ids: list[str], payment_method_id: str",
        "Order",
        _order(
            status,
            f"""
if len(item_ids) >= 1 and len(item_ids) == len(new_item_ids):
    if all(any(i.item_id == x and i.product_id == product_id for i in o.items) for x in item_ids):
        p = tool("retail.get_product_details", product_id=product_id)
        if all(any(v.item_id == x and v.available for v in p.variants) and all(x != y for y in item_ids) for x in new_item_ids):
            u = tool("retail.get_user_details", user_id=user_id)
            if any(m.payment_method_id == payment_method_id for m in u.payment_methods):
                changed = tool("retail.{tool}", order_id=order_id, item_ids=item_ids, new_item_ids=new_item_ids, payment_method_id=payment_method_id)
                return changed
""",
        ),
    )


ITEMS_SOURCE = _item_change("modify_order_items", "pending", "modify_pending_order_items")
EXCHANGE_SOURCE = _item_change("exchange_order", "delivered", "exchange_delivered_order_items")


def _products_change(name, status, tool, count):
    """Items of ``count`` products changed in one write; the products are read one by one.

    The reads are separate calls collected in a list, not a ``foreach``: after the
    paths of a loop of unknown length join, the verifier no longer knows which
    product reads the trace holds, and the rule over them is not proved for every
    input. One procedure per count keeps certification within its limit: one
    procedure for 1 to 3 products did not certify in 30 s, each count alone takes
    6 to 11 s. Each product read must own a replaced item, and each new item must
    be an available variant of a product read; these two tests, made separately,
    prove several times faster than the rule's own nesting.
    """
    reads = "\n".join(
        f'p{k} = tool("retail.get_product_details", product_id=product_ids[{k}])'
        for k in range(count)
    )
    products = "[" + ", ".join(f"p{k}" for k in range(count)) + "]"
    return _source(
        name,
        "order_id: str, product_ids: list[str], item_ids: list[str], new_item_ids: list[str], payment_method_id: str",
        "Order",
        _order(
            status,
            f"""
if len(item_ids) >= 1 and len(item_ids) == len(new_item_ids):
    if all(any(i.item_id == x and any(i.product_id == q for q in product_ids) for i in o.items) for x in item_ids):
{indent(reads, " " * 8)}
        ps = {products}
        if all(any(any(i.item_id == y and i.product_id == p.product_id for i in o.items) for y in item_ids) for p in ps):
            if all(any(any(v.item_id == x and v.available for v in p.variants) for p in ps) and all(x != y for y in item_ids) for x in new_item_ids):
                u = tool("retail.get_user_details", user_id=user_id)
                if any(m.payment_method_id == payment_method_id for m in u.payment_methods):
                    changed = tool("retail.{tool}", order_id=order_id, item_ids=item_ids, new_item_ids=new_item_ids, payment_method_id=payment_method_id)
                    return changed
""",
        ),
    )


PRODUCT_COUNTS = (2, 3, 4)
PRODUCTS_SOURCES = {
    (kind, count): _products_change(
        f"{name}_{count}_products", status, f"{tool}", count
    )
    for kind, name, status, tool in (
        ("modify", "modify_order_items", "pending", "modify_pending_order_items"),
        ("exchange", "exchange_order", "delivered", "exchange_delivered_order_items"),
    )
    for count in PRODUCT_COUNTS
}


def _plan(source, name, tool, key, *, requires=None, ensures=None):
    plan = parse_plan(source, plan_id="retail." + name, tools=TOOL_MAP, types=TYPES).plan
    contract = plan.contract
    if requires is not None:
        contract = replace(contract, requires=parse_expression(requires, {"args": plan.parameters}))
    if ensures is not None:
        schema = {"args": plan.parameters, "result": plan.result}
        contract = replace(contract, ensures=parse_expression(ensures, schema))
    # This call's write: every attempt is for the named order, and the returned
    # record is the result of one. The user of an address change is authenticated
    # inside the procedure, so the clause states only that the result is the write's.
    log = f'["retail.{tool}"]'
    effect = f"any(w.result == result for w in added.results{log})"
    if key is not None:
        effect = (
            f"all(w.args.{key} == args.{key} for w in added.attempts{log}) and "
            f"any(w.args.{key} == args.{key} and w.result == result for w in added.results{log})"
        )
    schema = effect_schema(TOOL_MAP, plan.parameters, plan.result)
    return replace(plan, contract=replace(contract, effect=parse_expression(effect, schema)))


SAME_ORDER = "result.order_id == args.order_id"
# The prototype's sub-plans require these of their caller.
KNOWN_ORDER = "args.order_id != ''"
NEW_ADDRESS = " and ".join(
    f"args.{name} != ''" for name in ("address1", "city", "state", "country", "new_zip")
)
PROCEDURES = (
    _plan(
        CANCEL_SOURCE,
        "cancel_order",
        "cancel_pending_order",
        "order_id",
        requires=KNOWN_ORDER + " and args.reason != ''",
        ensures=SAME_ORDER + " and result.status == 'cancelled'",
    ),
    _plan(
        ORDER_ADDRESS_SOURCE,
        "modify_order_address",
        "modify_pending_order_address",
        "order_id",
        requires=KNOWN_ORDER + " and " + NEW_ADDRESS,
        ensures=SAME_ORDER,
    ),
    _plan(
        PAYMENT_SOURCE,
        "modify_order_payment",
        "modify_pending_order_payment",
        "order_id",
        requires=KNOWN_ORDER,
        ensures=SAME_ORDER,
    ),
    _plan(
        ITEMS_SOURCE,
        "modify_order_items",
        "modify_pending_order_items",
        "order_id",
        requires=KNOWN_ORDER,
        ensures=SAME_ORDER + " and result.status == 'pending (item modified)'",
    ),
    _plan(
        RETURN_SOURCE,
        "return_order",
        "return_delivered_order_items",
        "order_id",
        requires=KNOWN_ORDER,
        ensures=SAME_ORDER + " and result.status == 'return requested'",
    ),
    _plan(
        EXCHANGE_SOURCE,
        "exchange_order",
        "exchange_delivered_order_items",
        "order_id",
        requires=KNOWN_ORDER,
        ensures=SAME_ORDER + " and result.status == 'exchange requested'",
    ),
    _plan(
        USER_ADDRESS_SOURCE,
        "modify_user_address",
        "modify_user_address",
        None,
        requires=NEW_ADDRESS,
    ),
    *(
        _plan(
            PRODUCTS_SOURCES[kind, count],
            f"{name}_{count}_products",
            tool,
            "order_id",
            requires=f"{KNOWN_ORDER} and len(args.product_ids) == {count}",
            ensures=f"{SAME_ORDER} and result.status == '{status}'",
        )
        for kind, name, tool, status in (
            ("modify", "modify_order_items", "modify_pending_order_items", "pending (item modified)"),
            ("exchange", "exchange_order", "exchange_delivered_order_items", "exchange requested"),
        )
        for count in PRODUCT_COUNTS
    ),
)


class RetailPlans:
    namespace, version, types = "tau2.retail.plans", "1", ()
    plans = PROCEDURES
