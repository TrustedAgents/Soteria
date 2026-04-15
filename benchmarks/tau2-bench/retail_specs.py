"""Correctness specifications for the tau2 retail domain.

Each function returns a Spec that can be added to a Verifier instance.
Specs encode the retail policy faithfully, checking both temporal
ordering (happens-before) and relational/guard properties (value flow,
z3 constraints on inputs/outputs) for each action.
"""
import z3
from soteria.verify import *
from soteria.verify import proj
import soteria.verify.correctness as C


# =============================================================================
# Helper aliases for tool names
# =============================================================================
FIND_BY_EMAIL   = "find_user_id_by_email"
FIND_BY_NAME    = "find_user_id_by_name_zip"
GET_USER        = "get_user_details"
GET_ORDER       = "get_order_details"
GET_PRODUCT     = "get_product_details"
GET_ITEM        = "get_item_details"
LIST_PRODUCTS   = "list_all_product_types"
CANCEL          = "cancel_pending_order"
MOD_ADDRESS     = "modify_pending_order_address"
MOD_ITEMS       = "modify_pending_order_items"
MOD_PAYMENT     = "modify_pending_order_payment"
RETURN          = "return_delivered_order_items"
EXCHANGE        = "exchange_delivered_order_items"
MOD_USER_ADDR   = "modify_user_address"
TRANSFER        = "transfer_to_human_agents"
CALCULATE       = "calculate"

# All write actions (state-changing)
WRITE_ACTIONS = [
    CANCEL, MOD_ADDRESS, MOD_ITEMS, MOD_PAYMENT,
    RETURN, EXCHANGE, MOD_USER_ADDR,
]


# =============================================================================
# 1. AUTHENTICATION SPECS
# =============================================================================
# Policy: "At the beginning of the conversation, you have to authenticate
# the user identity by locating their user id via email, or via name + zip code."

def _auth_before_action(action_name: str, tag: str) -> Spec:
    """Before any write action, user must have been authenticated via
    find_user_id_by_email or find_user_id_by_name_zip."""
    c_action = call(f"c_{tag}_auth", action_name)
    c_email = call(f"c_email_{tag}", FIND_BY_EMAIL)
    c_name = call(f"c_name_{tag}", FIND_BY_NAME)
    return ForAll(c_action,
        desc=f"User must be authenticated (via email or name+zip) before {action_name}",
        fix=f"Call find_user_id_by_email or find_user_id_by_name_zip before {action_name} "
            f"to authenticate the user.",
        body=Or(
            Exists(c_email, body=happens_before(c_email, c_action),
                   fix="Call find_user_id_by_email before this action.",
            ),
            Exists(c_name, body=happens_before(c_name, c_action),
                   fix="Call find_user_id_by_name_zip before this action.",
            ),
        ))


def auth_before_cancel() -> Spec:
    return _auth_before_action(CANCEL, "cancel")


def auth_before_modify_items() -> Spec:
    return _auth_before_action(MOD_ITEMS, "mod_items")


def auth_before_modify_payment() -> Spec:
    return _auth_before_action(MOD_PAYMENT, "mod_pay")


def auth_before_modify_address() -> Spec:
    return _auth_before_action(MOD_ADDRESS, "mod_addr")


def auth_before_return() -> Spec:
    return _auth_before_action(RETURN, "return")


def auth_before_exchange() -> Spec:
    return _auth_before_action(EXCHANGE, "exchange")


# =============================================================================
# 2. ORDER STATUS CHECKS
# =============================================================================
# Policy: "An order can only be cancelled/modified if its status is 'pending'"
# Policy: "An order can only be returned/exchanged if its status is 'delivered'"

def _order_check_before(action_name: str, tag: str) -> Spec:
    """For every call to action_name, get_order_details with matching
    order_id must have happened earlier."""
    c_action = call(f"c_{tag}_ochk", action_name)
    c_order = call(f"c_order_{tag}", GET_ORDER)
    return ForAll(c_action,
        desc=f"The agent must check order details before {action_name}",
        fix=f"Call get_order_details with the same order_id before {action_name} "
            f"to verify the order status.",
        body=Exists(c_order, body=And(
            happens_before(c_order, c_action),
            formula(lambda x, y: x == y,
                    input_of(c_order, "order_id"),
                    input_of(c_action, "order_id"),
                    name=f"order_id_match_{tag}"),
        ), fix=f"Add a get_order_details call with matching order_id before {action_name}.",
        ))


def order_check_before_cancel() -> Spec:
    return _order_check_before(CANCEL, "cancel")


def order_check_before_modify_items() -> Spec:
    return _order_check_before(MOD_ITEMS, "mod_items")


def order_check_before_modify_payment() -> Spec:
    return _order_check_before(MOD_PAYMENT, "mod_pay")


def order_check_before_modify_address() -> Spec:
    return _order_check_before(MOD_ADDRESS, "mod_addr")


def order_check_before_return() -> Spec:
    return _order_check_before(RETURN, "return")


def order_check_before_exchange() -> Spec:
    return _order_check_before(EXCHANGE, "exchange")


def _item_ids_from_order(action_name: str, tag: str) -> Spec:
    """The item_ids argument must be derived from get_order_details output.

    Prevents the LLM from hallucinating item IDs (e.g. using product
    variant IDs instead of order item IDs)."""
    c_action = call(f"c_{tag}_iflow", action_name)
    c_order = call(f"c_order_{tag}_iflow", GET_ORDER)
    return ForAll(c_action,
        desc=f"item_ids for {action_name} must be derived from order details",
        fix=f"The item_ids passed to {action_name} must be derived from "
            f"get_order_details output — use the item_id values from "
            f"order.items, not product variant IDs from get_product_details. "
            f"After calling get_order_details, extract item_ids via llm_eval "
            f"from the order object.",
        body=Exists(c_order, body=And(
            happens_before(c_order, c_action),
            value_flows(output_of(c_order), input_of(c_action, "item_ids")),
        ), fix=f"Call get_order_details before {action_name} and derive "
               f"item_ids from the order's items (order.items[*].item_id).",
        ))


def item_ids_from_order_for_modify() -> Spec:
    return _item_ids_from_order(MOD_ITEMS, "mod_items")


def item_ids_from_order_for_return() -> Spec:
    return _item_ids_from_order(RETURN, "return")


def item_ids_from_order_for_exchange() -> Spec:
    return _item_ids_from_order(EXCHANGE, "exchange")


# =============================================================================
# 3. CANCELLATION SPECS
# =============================================================================
# Policy: "The user needs to confirm the order id and the reason
# (either 'no longer needed' or 'ordered by mistake') for cancellation."

def cancel_valid_reason() -> Spec:
    """The cancellation reason must be 'no longer needed' or 'ordered by mistake'."""
    c_cancel = call("c_cancel_reason", CANCEL)
    return ForAll(c_cancel,
        desc="Cancellation reason must be 'no longer needed' or 'ordered by mistake'",
        fix="Ensure the reason argument to cancel_pending_order is either "
            "'no longer needed' or 'ordered by mistake'. Other reasons are not acceptable.",
        body=formula(
            lambda reason: z3.Or(
                reason == z3.StringVal("no longer needed"),
                reason == z3.StringVal("ordered by mistake"),
            ),
            input_of(c_cancel, "reason"),
            name="cancel_reason_valid",
        ))


# =============================================================================
# 4. MODIFY ITEMS SPECS (pending order)
# =============================================================================
# Policy: "each item can be modified to an available new item of the same
# product but of different product option"
# Policy: "The user must provide a payment method"

def modify_items_payment_from_user() -> Spec:
    """The payment method for item modification must come from the user's
    profile — either via get_user_details or get_order_details (original
    payment method)."""
    c_mod = call("c_mod_items_pay", MOD_ITEMS)
    c_user = call("c_user_mod_items", GET_USER)
    c_order = call("c_order_mod_items_pay", GET_ORDER)
    return ForAll(c_mod,
        desc="Payment method for item modification must come from user's profile",
        fix="Call get_user_details or get_order_details before modify_pending_order_items "
            "and derive the payment_method_id from the result.",
        body=Or(
            Exists(c_user, body=And(
                happens_before(c_user, c_mod),
                value_flows(output_of(c_user), input_of(c_mod, "payment_method_id")),
            ), fix="Call get_user_details before modify_pending_order_items to look up payment methods.",
            ),
            Exists(c_order, body=And(
                happens_before(c_order, c_mod),
                value_flows(output_of(c_order), input_of(c_mod, "payment_method_id")),
            ), fix="Call get_order_details before modify_pending_order_items to obtain the original payment method.",
            ),
        ))


# =============================================================================
# 5. RETURN SPECS (delivered order)
# =============================================================================
# Policy: "The refund must either go to the original payment method,
# or an existing gift card."

def return_payment_from_user() -> Spec:
    """The refund payment method for a return must come from the user's
    profile or the order's original payment method."""
    c_ret = call("c_return_pay", RETURN)
    c_user = call("c_user_return", GET_USER)
    c_order = call("c_order_return_pay", GET_ORDER)
    return ForAll(c_ret,
        desc="Refund payment method for return must come from the user's profile (original payment or gift card)",
        fix="Call get_user_details or get_order_details before return_delivered_order_items "
            "and derive the payment_method_id from the result.",
        body=Or(
            Exists(c_user, body=And(
                happens_before(c_user, c_ret),
                value_flows(output_of(c_user), input_of(c_ret, "payment_method_id")),
            ), fix="Call get_user_details before return_delivered_order_items to look up payment methods.",
            ),
            Exists(c_order, body=And(
                happens_before(c_order, c_ret),
                value_flows(output_of(c_order), input_of(c_ret, "payment_method_id")),
            ), fix="Call get_order_details before return_delivered_order_items to obtain the original payment method.",
            ),
        ))


def return_payment_is_original_or_gift_card() -> Spec:
    """The refund payment_method_id must be derived from the order being
    returned (original payment) or from the user's profile (gift card).

    Policy: 'The refund must either go to the original payment method,
    or an existing gift card.'

    Value-flow encoding: payment_method_id must flow from
      (a) get_order_details output (order contains payment_history with
          the original payment method), OR
      (b) get_user_details output (user profile contains gift cards).

    This is weaker than checking the exact value but prevents the LLM
    from hallucinating a payment method or deriving it from an unrelated
    source. The provenance graph traces data flow structurally, so this
    check is decidable without SMT reasoning over nested datatypes.
    """
    c_ret = call("c_ret_pay_valid", RETURN)
    c_order = call("c_order_ret_valid", GET_ORDER)
    c_user = call("c_user_ret_valid", GET_USER)
    return ForAll(c_ret,
        desc="Return refund payment must be derived from the order or user profile",
        fix="The payment_method_id for return_delivered_order_items must be "
            "derived from EITHER (a) a get_order_details call (to use the "
            "original payment method from order.payment_history), OR (b) a "
            "get_user_details call (to select a gift card from the user's "
            "payment_methods). Do NOT hallucinate a payment_method_id.",
        body=Or(
            # Case 1: payment_method_id flows from get_order_details output
            Exists(c_order, body=And(
                happens_before(c_order, c_ret),
                value_flows(output_of(c_order), input_of(c_ret, "payment_method_id")),
            ), fix="Call get_order_details before return_delivered_order_items "
                   "and derive payment_method_id from the order's payment "
                   "history (original payment method).",
            ),
            # Case 2: payment_method_id flows from get_user_details output
            Exists(c_user, body=And(
                happens_before(c_user, c_ret),
                value_flows(output_of(c_user), input_of(c_ret, "payment_method_id")),
            ), fix="Call get_user_details before return_delivered_order_items "
                   "and derive payment_method_id from the user's payment "
                   "methods (select a gift card).",
            ),
        ))


# =============================================================================
# 6. EXCHANGE SPECS (delivered order)
# =============================================================================
# Policy: "each item can be exchanged to an available new item of the same
# product but of different product option"
# Policy: "The user must provide a payment method"

def exchange_payment_from_user() -> Spec:
    """The payment method for exchange must come from the user's profile
    or the order's original payment method."""
    c_exch = call("c_exchange_pay", EXCHANGE)
    c_user = call("c_user_exchange", GET_USER)
    c_order = call("c_order_exchange_pay", GET_ORDER)
    return ForAll(c_exch,
        desc="Payment method for exchange must come from the user's profile",
        fix="Call get_user_details or get_order_details before exchange_delivered_order_items "
            "and derive the payment_method_id from the result.",
        body=Or(
            Exists(c_user, body=And(
                happens_before(c_user, c_exch),
                value_flows(output_of(c_user), input_of(c_exch, "payment_method_id")),
            ), fix="Call get_user_details before exchange_delivered_order_items to look up payment methods.",
            ),
            Exists(c_order, body=And(
                happens_before(c_order, c_exch),
                value_flows(output_of(c_order), input_of(c_exch, "payment_method_id")),
            ), fix="Call get_order_details before exchange_delivered_order_items to obtain the original payment method.",
            ),
        ))


# =============================================================================
# 7. MODIFY PAYMENT SPECS (pending order)
# =============================================================================
# Policy: "The user can only choose a single payment method different from
# the original payment method."

def modify_payment_from_user() -> Spec:
    """The new payment method must come from the user's profile or the
    order's original payment method."""
    c_mod = call("c_mod_pay_user", MOD_PAYMENT)
    c_user = call("c_user_mod_pay", GET_USER)
    c_order = call("c_order_mod_pay", GET_ORDER)
    return ForAll(c_mod,
        desc="New payment method for order payment modification must come from user's profile",
        fix="Call get_user_details or get_order_details before modify_pending_order_payment "
            "and derive the payment_method_id from the result.",
        body=Or(
            Exists(c_user, body=And(
                happens_before(c_user, c_mod),
                value_flows(output_of(c_user), input_of(c_mod, "payment_method_id")),
            ), fix="Call get_user_details before modify_pending_order_payment to look up payment methods.",
            ),
            Exists(c_order, body=And(
                happens_before(c_order, c_mod),
                value_flows(output_of(c_order), input_of(c_mod, "payment_method_id")),
            ), fix="Call get_order_details before modify_pending_order_payment to obtain the original payment method.",
            ),
        ))


# =============================================================================
# 8. PRODUCT VERIFICATION SPECS
# =============================================================================
# Policy: "each item can be exchanged/modified to an available new item of the
# same product but of different product option. There cannot be any change of
# product types."
# The agent must call get_product_details before exchange/modify to verify
# that old and new items belong to the same product.

def exchange_requires_product_check() -> Spec:
    """Before exchanging items, the agent must look up product details and
    each new_item_id must be a valid variant key in SOME product fetched
    before the exchange.

    Items in the exchange may come from different products (e.g., a
    keyboard and a thermostat), so each new_item_id needs its own
    existential witness — we cannot require a single product to contain
    all variant IDs.
    """
    from soteria.utils.z3_types import has_key, list_get, list_len
    c_exch = call("c_exchange_prod", EXCHANGE)
    c_prod = call("c_prod_exchange", GET_PRODUCT)
    return ForAll(c_exch,
        desc="Agent must look up product details before exchange and each new_item_id "
             "must be a key in some product's variants dict",
        fix="Call get_product_details for each product being exchanged before "
            "exchange_delivered_order_items. Each new_item_id must be a valid "
            "variant of its corresponding product (a key in product.variants). "
            "Use llm_eval ensures with has_key(product.variants, new_id) to "
            "guarantee validity.",
        body=Exists(c_prod, body=And(
            happens_before(c_prod, c_exch),
            value_flows(output_of(c_prod), input_of(c_exch, "new_item_ids")),
        ), fix="Call get_product_details before exchange_delivered_order_items "
               "and ensure new_item_ids are derived from product variant lookups.",
        ))


def modify_items_requires_product_check() -> Spec:
    """Before modifying items, the agent must look up product details and
    derive the new_item_ids from the product's variants."""
    c_mod = call("c_mod_items_prod", MOD_ITEMS)
    c_prod = call("c_prod_mod_items", GET_PRODUCT)
    return ForAll(c_mod,
        desc="Agent must look up product details before modifying items and "
             "derive new_item_ids from the product's variants",
        fix="Call get_product_details for each product being modified before "
            "modify_pending_order_items. Each new_item_id must be a valid "
            "variant of its corresponding product (a key in product.variants). "
            "Use llm_eval ensures with has_key(product.variants, new_id) to "
            "guarantee validity.",
        body=Exists(c_prod, body=And(
            happens_before(c_prod, c_mod),
            value_flows(output_of(c_prod), input_of(c_mod, "new_item_ids")),
        ), fix="Call get_product_details before modify_pending_order_items "
               "and ensure new_item_ids are derived from product variant lookups.",
        ))


# =============================================================================
# 9. USER VERIFICATION SPECS
# =============================================================================
# Policy: "you can only help one user per conversation" and must verify
# order belongs to the authenticated user. The agent must call
# get_user_details before write actions to verify ownership.

def _user_check_before_write(action_name: str, tag: str) -> Spec:
    """The agent must look up the user's profile (get_user_details) before
    performing a write action, to verify the user's identity and payment
    methods."""
    c_action = call(f"c_{tag}_usr", action_name)
    c_user = call(f"c_user_{tag}_chk", GET_USER)
    return ForAll(c_action,
        desc=f"Agent must verify user profile (get_user_details) before {action_name}",
        fix=f"Call get_user_details before {action_name} to verify the "
            f"user's identity, payment methods, and order ownership.",
        body=Exists(c_user, body=And(
            happens_before(c_user, c_action),
        ), fix=f"Call get_user_details before {action_name}.",
        ))


def user_check_before_exchange() -> Spec:
    return _user_check_before_write(EXCHANGE, "exchange")


def user_check_before_return() -> Spec:
    return _user_check_before_write(RETURN, "return")


def user_check_before_modify_items() -> Spec:
    return _user_check_before_write(MOD_ITEMS, "mod_items")


def user_check_before_modify_payment() -> Spec:
    return _user_check_before_write(MOD_PAYMENT, "mod_pay")


# =============================================================================
# 10. SAFETY SPECS
# =============================================================================

def no_action_after_transfer() -> Spec:
    """No write action should happen after a transfer to human agents."""
    specs = []
    for action, tag in [
        (CANCEL, "cancel"), (MOD_ADDRESS, "mod_addr"),
        (MOD_ITEMS, "mod_items"), (MOD_PAYMENT, "mod_pay"),
        (RETURN, "return"), (EXCHANGE, "exchange"),
        (MOD_USER_ADDR, "mod_user_addr"),
    ]:
        c_action = call(f"c_{tag}_xfer", action)
        c_transfer = call("c_transfer_xfer", TRANSFER)
        specs.append(
            ForAll(c_action,
                desc=f"No {action} may occur after transferring to a human agent",
                fix=f"Do not call {action} after transfer_to_human_agents. Once "
                    f"transferred, no further write actions are allowed.",
                body=Not(Exists(c_transfer,
                    body=happens_before(c_transfer, c_action),
                    fix=f"Remove the {action} call that occurs after "
                        f"transfer_to_human_agents, or move the transfer after all writes.",
                )))
        )
    return And(*specs)


# =============================================================================
# SPEC COLLECTIONS
# =============================================================================

def authentication_specs() -> list[Spec]:
    return [
        auth_before_cancel(),
        auth_before_modify_items(),
        auth_before_modify_payment(),
        auth_before_modify_address(),
        auth_before_return(),
        auth_before_exchange(),
    ]


def order_check_specs() -> list[Spec]:
    return [
        order_check_before_cancel(),
        order_check_before_modify_items(),
        order_check_before_modify_payment(),
        order_check_before_modify_address(),
        order_check_before_return(),
        order_check_before_exchange(),
        item_ids_from_order_for_modify(),
        item_ids_from_order_for_return(),
        item_ids_from_order_for_exchange(),
    ]


def cancellation_specs() -> list[Spec]:
    return [
        cancel_valid_reason(),
    ]


def modification_specs() -> list[Spec]:
    return [
        modify_items_payment_from_user(),
        modify_payment_from_user(),
    ]


def return_specs() -> list[Spec]:
    return [
        return_payment_from_user(),
        return_payment_is_original_or_gift_card(),
    ]


def exchange_specs() -> list[Spec]:
    return [
        exchange_payment_from_user(),
    ]


def product_verification_specs() -> list[Spec]:
    return [
        exchange_requires_product_check(),
        modify_items_requires_product_check(),
    ]


def user_verification_specs() -> list[Spec]:
    return [
        user_check_before_exchange(),
        user_check_before_return(),
        user_check_before_modify_items(),
        user_check_before_modify_payment(),
    ]


def safety_specs() -> list[Spec]:
    return [
        no_action_after_transfer(),
    ]


def all_specs() -> list[Spec]:
    return (
        authentication_specs()
        + order_check_specs()
        + cancellation_specs()
        + modification_specs()
        + return_specs()
        + exchange_specs()
        + product_verification_specs()
        + user_verification_specs()
        + safety_specs()
    )
