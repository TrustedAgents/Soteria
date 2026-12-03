"""The retail formal specifications, in the refactored trace DSL.

The source is the prototype's ``retail_specs.py`` (36 entries), checked against
``policy.md`` in this folder. ``COVERAGE.md`` maps each policy sentence to its
entry and lists what was removed, replaced and added. Confirmation by the user and
the other natural-language rules remain agent-policy instructions; they are not
proof claims.
"""

from soteria import Policy, Specification, TaskType, trace_schema
from soteria.authoring import parse_expression

from .catalog import TOOL_MAP, record

TASK = TaskType("tau2.retail", context=record(), required_policy_sets=("tau2.retail.policies",))
SCHEMA = trace_schema(TOOL_MAP, TASK.context)

IDENTITY = ("find_user_id_by_email", "find_user_id_by_name_zip")
ORDER_WRITES = (
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
)
# Everything that reads or changes customer, order or product data.
DATA_TOOLS = (
    "get_user_details",
    "get_order_details",
    "get_product_details",
    "get_item_details",
    "list_all_product_types",
    "modify_user_address",
    *ORDER_WRITES,
)
# Writes that change a gift card balance at once.
BALANCE_WRITES = (
    "cancel_pending_order",
    "modify_pending_order_items",
    "modify_pending_order_payment",
)


def log(kind, tool):
    return f'{kind}["retail.{tool}"]'


def exists(tool, variable, predicate):
    return f"any({predicate} for {variable} in {log('results', tool)})"


def every(tool, predicate):
    return f"all({predicate} for c in {log('attempts', tool)})"


def each(tools, predicate):
    return " and ".join(every(tool, predicate) for tool in tools)


def authenticated(identity=None):
    """An identity lookup succeeded before the call; with ``identity``, for that user."""
    match = "a.index < c.index" + ("" if identity is None else f" and a.result == {identity}")
    return "(" + " or ".join(exists(tool, "a", match) for tool in IDENTITY) + ")"


def recent_order(extra="True"):
    # A failed or uncertain write may have changed the order, so any attempt on it
    # invalidates the observation.
    fresh = " and ".join(
        f"all(w.index <= o.index or w.index >= c.index or w.args.order_id != c.args.order_id for w in {log('attempts', name)})"
        for name in ORDER_WRITES
    )
    return exists(
        "get_order_details",
        "o",
        f"o.index < c.index and o.args.order_id == c.args.order_id and ({fresh}) and ({extra})",
    )


def profile(extra, *, balances=False):
    """The order owner's observed profile.

    No tool adds or removes a payment method, so an earlier profile serves for
    membership of the method. A balance needs a profile no balance-changing
    attempt has followed.
    """
    fresh = " and ".join(
        f"all(w.index <= u.index or w.index >= c.index for w in {log('attempts', name)})"
        for name in (BALANCE_WRITES if balances else ())
    )
    return exists(
        "get_user_details",
        "u",
        f"u.index < c.index and u.args.user_id == o.result.user_id and ({fresh or 'True'}) and ({extra})",
    )


def spec(name, rule, formula):
    return Policy(
        "tau2.retail." + name,
        rule,
        (Specification("tau2.retail." + name + ".spec", parse_expression(formula, SCHEMA)),),
    )


PAID_BEFORE = "any(p.payment_method_id == c.args.payment_method_id for p in o.result.payment_history)"
IN_PROFILE = "any(m.payment_method_id == c.args.payment_method_id for m in u.result.payment_methods)"
ITEMS_IN_ORDER = "all(any(i.item_id == x for i in o.result.items) for x in c.args.item_ids)"
# A new item is an available variant of the product of an item being replaced, per
# an observed product, and is not one of the replaced items. The tool pairs old
# and new items by position, which a formula over the two lists cannot. The
# call's own lists are the outer quantifiers: the verifier expands a list it knows
# only there, and could not prove the rule with the order's items outermost.
SAME_PRODUCT = (
    "all("
    + exists(
        "get_product_details",
        "p",
        "p.index < c.index and any(v.item_id == x and v.available for v in p.result.variants) "
        "and any(any(i.item_id == y and i.product_id == p.result.product_id for i in o.result.items) for y in c.args.item_ids)",
    )
    + " and all(x != y for y in c.args.item_ids) for x in c.args.new_item_ids)"
)
COVERS_TOTAL = (
    "any(m.payment_method_id == c.args.payment_method_id and (m.source != 'gift_card' or "
    "all(p.transaction_type != 'payment' or m.balance_cents >= p.amount_cents for p in o.result.payment_history)) "
    "for m in u.result.payment_methods)"
)


def status(tool, required, action, phrase):
    return spec(
        f"{action}_requires_{required}",
        f"Look up the order first; {phrase} only while its status is '{required}'.",
        every(tool, recent_order(f"o.result.status == '{required}'")),
    )


def item_change(tool, action, verb):
    prefix = "modify_items" if action == "modify" else action
    return [
        spec(
            f"{action}_items_from_order",
            f"Every item to be {verb} is an item of the freshly observed order.",
            every(tool, recent_order(ITEMS_IN_ORDER)),
        ),
        spec(
            f"{prefix}_same_product_available",
            f"Every new item is an available variant, per observed product details, of the product of an item being {verb}, and is not one of those items.",
            every(tool, recent_order(SAME_PRODUCT)),
        ),
        spec(
            f"{prefix}_payment_from_order_or_profile",
            "The payment method for the price difference is one the order was paid with, or is in the owner's observed profile.",
            every(tool, recent_order(f"{PAID_BEFORE} or {profile(IN_PROFILE)}")),
        ),
    ]


POLICIES = [
    spec(
        "authenticate_first",
        "Locate the user by email or by name and zip code before any lookup or change of customer, order or product data.",
        each(DATA_TOOLS, authenticated()),
    ),
    spec(
        "user_access_is_authenticated_user",
        "A profile is read, and a default address changed, only for the user id that authentication returned.",
        each(("get_user_details", "modify_user_address"), authenticated("c.args.user_id")),
    ),
    spec(
        "single_user_per_conversation",
        "Every successful authentication in the conversation returns the same user.",
        " and ".join(
            f"all(all(a.result == b.result for b in {log('results', second)}) for a in {log('results', first)})"
            for first, second in (
                (IDENTITY[0], IDENTITY[0]),
                (IDENTITY[1], IDENTITY[1]),
                (IDENTITY[0], IDENTITY[1]),
            )
        ),
    ),
    spec(
        "order_write_owned_by_authenticated_user",
        "An order is changed only if its fresh details show the authenticated user as its owner.",
        each(ORDER_WRITES, recent_order(authenticated("o.result.user_id"))),
    ),
    status("cancel_pending_order", "pending", "cancel", "it is cancelled"),
    status(
        "modify_pending_order_address", "pending", "modify_address", "its address is changed"
    ),
    status("modify_pending_order_items", "pending", "modify_items", "its items are changed"),
    status(
        "modify_pending_order_payment", "pending", "modify_payment", "its payment is changed"
    ),
    status("return_delivered_order_items", "delivered", "return", "items are returned"),
    status("exchange_delivered_order_items", "delivered", "exchange", "items are exchanged"),
    spec(
        "exchange_or_modify_items_once_per_order",
        "Items of an order are modified at most once, and exchanged at most once.",
        " and ".join(
            every(
                tool,
                f"all(w.index >= c.index or w.args.order_id != c.args.order_id for w in {log('results', tool)})",
            )
            for tool in ("modify_pending_order_items", "exchange_delivered_order_items")
        ),
    ),
    spec(
        "modify_payment_differs_from_original",
        "The new payment method differs from the one the order was paid with.",
        every(
            "modify_pending_order_payment",
            recent_order(
                "all(p.payment_method_id != c.args.payment_method_id for p in o.result.payment_history)"
            ),
        ),
    ),
    spec(
        "modify_payment_in_profile_and_covered",
        "The new payment method is in the owner's freshly observed profile, and a gift card covers the order total.",
        every("modify_pending_order_payment", recent_order(profile(COVERS_TOTAL, balances=True))),
    ),
    *item_change("modify_pending_order_items", "modify", "modified"),
    *item_change("exchange_delivered_order_items", "exchange", "exchanged"),
    spec(
        "return_items_from_order",
        "Every item to be returned is an item of the freshly observed order.",
        every("return_delivered_order_items", recent_order(ITEMS_IN_ORDER)),
    ),
    spec(
        "return_refund_to_original_or_gift_card",
        "The refund goes to the payment method the order was paid with, or to a gift card in the owner's observed profile.",
        every(
            "return_delivered_order_items",
            recent_order(
                f"{PAID_BEFORE} or "
                + profile(
                    "any(m.payment_method_id == c.args.payment_method_id and m.source == 'gift_card' for m in u.result.payment_methods)"
                )
            ),
        ),
    ),
    spec(
        "transfer_requires_order_context",
        "After authenticating a user, look up an order before transferring.",
        every(
            "transfer_to_human_agents",
            " and ".join(
                f"all(a.index >= c.index or {exists('get_order_details', 'o', 'o.index < c.index')} for a in {log('results', tool)})"
                for tool in IDENTITY
            ),
        ),
    ),
    spec(
        "transfer_after_order_requires_user_check",
        "After looking up an order, read a user profile before transferring.",
        every(
            "transfer_to_human_agents",
            f"all(o.index >= c.index or {exists('get_user_details', 'u', 'u.index < c.index')} for o in {log('results', 'get_order_details')})",
        ),
    ),
]

if len({policy.id for policy in POLICIES}) != len(POLICIES):
    raise ValueError("Retail specification entries must have distinct names")


class RetailPolicies:
    namespace, version, types = "tau2.retail.policies", "1", ()
    policies = tuple(POLICIES)
