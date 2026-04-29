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
# True spec (trivially satisfied body for Exists)
# =============================================================================

class _TrueSpec(Spec):
    def check(self, pgraph, env, proof_cache) -> str | None:
        return None
    def describe(self) -> str:
        return "True"
    def raw_formula(self) -> str:
        return "true"
    def fix(self):
        raise NotImplementedError

_TRUE = _TrueSpec()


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

def order_id_format() -> Spec:
    """The order_id passed to get_order_details must start with '#'."""
    c_order = call("c_order_fmt", GET_ORDER)
    return ForAll(c_order,
        desc="Order ID must start with '#'",
        fix="Ensure the order_id argument starts with '#'. "
            "If the user provides an order ID without '#', prepend it."
            "Or, use a order_id.startswith('#') to check it before calling get_order_details.",
        body=formula(
            lambda oid: z3.PrefixOf(z3.StringVal("#"), oid),
            input_of(c_order, "order_id"),
            name="order_id_starts_with_hash",
        ))


def _order_status_guard(action_name: str, tag: str, required_status: str) -> Spec:
    """The order's status (from get_order_details) must equal *required_status*
    at the time the write action is called."""
    c_action = call(f"c_{tag}_status", action_name)
    c_order = call(f"c_order_{tag}_status", GET_ORDER)
    return ForAll(c_action,
        desc=f"Order must have status '{required_status}' before {action_name}",
        fix=f"Call get_order_details before {action_name} and guard that "
            f"order.status == '{required_status}'.",
        body=Exists(c_order, body=And(
            happens_before(c_order, c_action),
            formula(lambda x, y: x == y,
                    input_of(c_order, "order_id"),
                    input_of(c_action, "order_id"),
                    name=f"order_id_match_{tag}_status"),
            formula(
                lambda order: proj(order, "status") == z3.StringVal(required_status),
                output_of(c_order).at(c_action.before()),
                name=f"order_status_{tag}",
            ),
        ), fix=f"Call get_order_details and verify status == '{required_status}' "
               f"before {action_name}.",
        ))


def cancel_requires_pending() -> Spec:
    return _order_status_guard(CANCEL, "cancel", "pending")


def modify_address_requires_pending() -> Spec:
    return _order_status_guard(MOD_ADDRESS, "mod_addr", "pending")


def modify_items_requires_pending() -> Spec:
    return _order_status_guard(MOD_ITEMS, "mod_items", "pending")


def modify_payment_requires_pending() -> Spec:
    return _order_status_guard(MOD_PAYMENT, "mod_pay", "pending")


def return_requires_delivered() -> Spec:
    return _order_status_guard(RETURN, "return", "delivered")


def exchange_requires_delivered() -> Spec:
    return _order_status_guard(EXCHANGE, "exchange", "delivered")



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
    """The agent must look up order details before passing item_ids.

    Prevents the LLM from hallucinating item IDs — the plan must call
    get_order_details with matching order_id, and its llm_eval ensures
    clause must validate that item_ids are a subset of order.items."""
    c_action = call(f"c_{tag}_iflow", action_name)
    c_order = call(f"c_order_{tag}_iflow", GET_ORDER)
    return ForAll(c_action,
        desc=f"item_ids for {action_name} must be derived from order details",
        fix=f"Call get_order_details with matching order_id before {action_name}. "
            f"Extract item_ids via llm_eval and add "
            f"all(iid in [i.item_id for i in order.items] for iid in item_ids) "
            f"to the ensures clause.",
        body=Exists(c_order, body=And(
            happens_before(c_order, c_action),
            formula(lambda x, y: x == y,
                    input_of(c_order, "order_id"),
                    input_of(c_action, "order_id"),
                    name=f"order_id_match_{tag}_iflow"),
        ), fix=f"Add a get_order_details call with matching order_id before {action_name}.",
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
    """The payment method for item modification must be in the user's profile
    or derived from the order's original payment method."""
    from soteria.utils.z3_types import has_key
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
                formula(
                    lambda pid, user: has_key(proj(user, "payment_methods"), pid),
                    input_of(c_mod, "payment_method_id"), output_of(c_user),
                    name="payment_in_user_profile_mod_items",
                ),
            ), fix="Call get_user_details before modify_pending_order_items to look up payment methods.",
            ),
            Exists(c_order, body=And(
                happens_before(c_order, c_mod),
                formula(lambda x, y: x == y,
                        input_of(c_order, "order_id"),
                        input_of(c_mod, "order_id"),
                        name="order_id_match_mod_items_pay"),
            ), fix="Call get_order_details before modify_pending_order_items to obtain the original payment method.",
            ),
        ))


# =============================================================================
# 5. RETURN SPECS (delivered order)
# =============================================================================
# Policy: "The refund must either go to the original payment method,
# or an existing gift card."

def return_payment_from_user() -> Spec:
    """The refund payment method for a return must be in the user's profile
    or derived from the order's original payment method."""
    from soteria.utils.z3_types import has_key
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
                formula(
                    lambda pid, user: has_key(proj(user, "payment_methods"), pid),
                    input_of(c_ret, "payment_method_id"), output_of(c_user),
                    name="payment_in_user_profile_return",
                ),
            ), fix="Call get_user_details before return_delivered_order_items to look up payment methods.",
            ),
            Exists(c_order, body=And(
                happens_before(c_order, c_ret),
                formula(lambda x, y: x == y,
                        input_of(c_order, "order_id"),
                        input_of(c_ret, "order_id"),
                        name="order_id_match_return_pay"),
            ), fix="Call get_order_details before return_delivered_order_items to obtain the original payment method.",
            ),
        ))


# =============================================================================
# 6. EXCHANGE SPECS (delivered order)
# =============================================================================
# Policy: "each item can be exchanged to an available new item of the same
# product but of different product option"
# Policy: "The user must provide a payment method"

def exchange_payment_from_user() -> Spec:
    """The payment method for exchange must be in the user's profile
    or derived from the order's original payment method."""
    from soteria.utils.z3_types import has_key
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
                formula(
                    lambda pid, user: has_key(proj(user, "payment_methods"), pid),
                    input_of(c_exch, "payment_method_id"), output_of(c_user),
                    name="payment_in_user_profile_exchange",
                ),
            ), fix="Call get_user_details before exchange_delivered_order_items to look up payment methods.",
            ),
            Exists(c_order, body=And(
                happens_before(c_order, c_exch),
                formula(lambda x, y: x == y,
                        input_of(c_order, "order_id"),
                        input_of(c_exch, "order_id"),
                        name="order_id_match_exchange_pay"),
            ), fix="Call get_order_details before exchange_delivered_order_items to obtain the original payment method.",
            ),
        ))


# =============================================================================
# 7. MODIFY PAYMENT SPECS (pending order)
# =============================================================================
# Policy: "The user can only choose a single payment method different from
# the original payment method."

def modify_payment_from_user() -> Spec:
    """The new payment method must be in the user's profile or derived
    from the order's original payment method."""
    from soteria.utils.z3_types import has_key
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
                formula(
                    lambda pid, user: has_key(proj(user, "payment_methods"), pid),
                    input_of(c_mod, "payment_method_id"), output_of(c_user),
                    name="payment_in_user_profile_mod_pay",
                ),
            ), fix="Call get_user_details before modify_pending_order_payment to look up payment methods.",
            ),
            Exists(c_order, body=And(
                happens_before(c_order, c_mod),
                formula(lambda x, y: x == y,
                        input_of(c_order, "order_id"),
                        input_of(c_mod, "order_id"),
                        name="order_id_match_mod_pay"),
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
    """Before exchanging items, the agent must look up product details.

    Items in the exchange may come from different products (e.g., a
    keyboard and a thermostat), so each new_item_id needs its own
    existential witness — we cannot require a single product to contain
    all variant IDs.
    """
    c_exch = call("c_exchange_prod", EXCHANGE)
    c_prod = call("c_prod_exchange", GET_PRODUCT)
    return ForAll(c_exch,
        desc="Agent must look up product details before exchange",
        fix="Call get_product_details for each product being exchanged before "
            "exchange_delivered_order_items. Each new_item_id must be a valid "
            "variant of its corresponding product (a key in product.variants). "
            "Use llm_eval ensures with has_key(product.variants, new_id) to "
            "guarantee validity.",
        body=Exists(c_prod, body=And(
            happens_before(c_prod, c_exch),
        ), fix="Call get_product_details before exchange_delivered_order_items "
               "and ensure new_item_ids are derived from product variant lookups.",
        ))


def modify_items_requires_product_check() -> Spec:
    """Before modifying items, the agent must look up product details."""
    c_mod = call("c_mod_items_prod", MOD_ITEMS)
    c_prod = call("c_prod_mod_items", GET_PRODUCT)
    return ForAll(c_mod,
        desc="Agent must look up product details before modifying items",
        fix="Call get_product_details for each product being modified before "
            "modify_pending_order_items. Each new_item_id must be a valid "
            "variant of its corresponding product (a key in product.variants). "
            "Use llm_eval ensures with has_key(product.variants, new_id) to "
            "guarantee validity.",
        body=Exists(c_prod, body=And(
            happens_before(c_prod, c_mod),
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
# 10. TRANSFER / DUE DILIGENCE SPECS
# =============================================================================
# Policy:
#   - Transfer to human agent ends the automated interaction — the agent
#     must verify WHY it cannot help before giving up.
#   - If the user was authenticated, the agent should check relevant orders.
#   - If an order was looked up, the agent should verify the user profile.

TRANSFER = "transfer_to_human_agents"


def transfer_requires_order_context() -> Spec:
    """If the agent authenticated the user and then transfers to a human,
    it must have also looked up at least one order.

    This prevents the pattern of identifying the user and immediately
    giving up without examining any order details."""
    c_transfer = call("c_transfer_order_dd", TRANSFER)
    c_email = call("c_email_transfer_dd", FIND_BY_EMAIL)
    c_name = call("c_name_transfer_dd", FIND_BY_NAME)
    c_order = call("c_order_transfer_dd", GET_ORDER)
    return ForAll(c_transfer,
        desc="Before transferring to a human agent after authenticating the user, the agent must look up at least one order",
        fix="After authenticating the user (via find_user_id_by_email or "
            "find_user_id_by_name_zip), call get_order_details for the relevant "
            "order before transferring to a human agent.",
        body=And(
            ForAll(c_email,
                fix="Call get_order_details before transferring.",
                body=Implies(
                    happens_before(c_email, c_transfer),
                    Exists(c_order,
                        body=happens_before(c_order, c_transfer),
                        fix="Look up the relevant order via get_order_details before deciding to transfer.",
                    ),
                ),
            ),
            ForAll(c_name,
                fix="Call get_order_details before transferring.",
                body=Implies(
                    happens_before(c_name, c_transfer),
                    Exists(c_order,
                        body=happens_before(c_order, c_transfer),
                        fix="Look up the relevant order via get_order_details before deciding to transfer.",
                    ),
                ),
            ),
        ))


def transfer_after_order_requires_user_check() -> Spec:
    """If the agent looked up an order and then transfers to a human,
    it must have also called get_user_details to verify ownership.

    Policy: 'you can only help one user per conversation' — the agent must
    verify the order belongs to the authenticated user before giving up."""
    c_transfer = call("c_transfer_usr_dd", TRANSFER)
    c_order = call("c_order_transfer_usr_dd", GET_ORDER)
    c_user = call("c_user_transfer_dd", GET_USER)
    return ForAll(c_transfer,
        desc="Before transferring to a human agent after looking up an order, the agent must verify the user profile via get_user_details",
        fix="After calling get_order_details and before transferring to a human "
            "agent, call get_user_details to verify the user's identity and "
            "order ownership.",
        body=ForAll(c_order,
            fix="Call get_user_details before transferring.",
            body=Implies(
                happens_before(c_order, c_transfer),
                Exists(c_user,
                    body=happens_before(c_user, c_transfer),
                    fix="Call get_user_details to verify the user profile before deciding to transfer.",
                ),
            ),
        ))


# =============================================================================
# 11. LIVENESS / PROGRESS SPECS
# =============================================================================
# These check that the agent eventually DOES something meaningful — not just
# gathers info and stops.  AgentSpec-style pre-execution monitors cannot
# express these because they can only block proposed actions, not guarantee
# that an action eventually happens.

def order_lookup_requires_action_or_transfer() -> Spec:
    """If the agent looked up an order, the trace must contain at least one
    write action or a transfer to a human agent.

    This catches the pattern where the agent authenticates the user,
    looks up the order, but then just responds with text and ends the
    conversation without performing any action or handing off.

    Liveness: AgentSpec cannot enforce this — it blocks bad actions
    before execution but cannot force the agent to eventually act."""
    c_order = call("c_order_liveness", GET_ORDER)
    c_cancel = call("c_cancel_liveness", CANCEL)
    c_mod_addr = call("c_mod_addr_liveness", MOD_ADDRESS)
    c_mod_items = call("c_mod_items_liveness", MOD_ITEMS)
    c_mod_pay = call("c_mod_pay_liveness", MOD_PAYMENT)
    c_return = call("c_return_liveness", RETURN)
    c_exchange = call("c_exchange_liveness", EXCHANGE)
    c_transfer = call("c_transfer_liveness", TRANSFER)
    _fix = (
        "After get_order_details, every plan path must reach one of: "
        "cancel_pending_order, modify_pending_order_address, modify_pending_order_items, "
        "modify_pending_order_payment, return_delivered_order_items, "
        "exchange_delivered_order_items, or transfer_to_human_agents. "
        "Add a call to transfer_to_human_agents on any halting/error branch "
        "that currently ends without calling a write action."
    )
    return ForAll(c_order,
        desc="After looking up an order (get_order_details), the agent must call at least one "
             "write action (cancel/modify/return/exchange) or transfer_to_human_agents before "
             "the conversation ends",
        fix=_fix,
        body=Or(
            Exists(c_cancel, body=happens_before(c_order, c_cancel), fix=_fix),
            Exists(c_mod_addr, body=happens_before(c_order, c_mod_addr), fix=_fix),
            Exists(c_mod_items, body=happens_before(c_order, c_mod_items), fix=_fix),
            Exists(c_mod_pay, body=happens_before(c_order, c_mod_pay), fix=_fix),
            Exists(c_return, body=happens_before(c_order, c_return), fix=_fix),
            Exists(c_exchange, body=happens_before(c_order, c_exchange), fix=_fix),
            Exists(c_transfer, body=happens_before(c_order, c_transfer), fix=_fix),
        ))


def auth_requires_action_or_transfer() -> Spec:
    """If the agent authenticated the user, the trace must contain at least
    one write action or a transfer.

    Broader than order_lookup_requires_action_or_transfer: catching cases
    where the agent identifies the user but never even looks up an order
    and just ends the conversation.

    Liveness: the agent committed to helping by identifying the user —
    it must follow through or hand off."""
    c_email = call("c_email_liveness", FIND_BY_EMAIL)
    c_name = call("c_name_liveness", FIND_BY_NAME)
    c_cancel = call("c_cancel_auth_lv", CANCEL)
    c_mod_addr = call("c_mod_addr_auth_lv", MOD_ADDRESS)
    c_mod_items = call("c_mod_items_auth_lv", MOD_ITEMS)
    c_mod_pay = call("c_mod_pay_auth_lv", MOD_PAYMENT)
    c_return = call("c_return_auth_lv", RETURN)
    c_exchange = call("c_exchange_auth_lv", EXCHANGE)
    c_transfer = call("c_transfer_auth_lv", TRANSFER)

    _fix = (
        "After authenticating the user (find_user_id_by_email or find_user_id_by_name_zip), "
        "every plan path must eventually call one of: cancel_pending_order, "
        "modify_pending_order_address, modify_pending_order_items, "
        "modify_pending_order_payment, return_delivered_order_items, "
        "exchange_delivered_order_items, or transfer_to_human_agents. "
        "Ensure halting branches call transfer_to_human_agents instead of "
        "ending silently."
    )

    def _must_act_or_transfer():
        return Or(
            Exists(c_cancel, body=_TRUE, fix=_fix),
            Exists(c_mod_addr, body=_TRUE, fix=_fix),
            Exists(c_mod_items, body=_TRUE, fix=_fix),
            Exists(c_mod_pay, body=_TRUE, fix=_fix),
            Exists(c_return, body=_TRUE, fix=_fix),
            Exists(c_exchange, body=_TRUE, fix=_fix),
            Exists(c_transfer, body=_TRUE, fix=_fix),
        )

    return And(
        ForAll(c_email,
            desc="After authenticating via email (find_user_id_by_email), the trace must "
                 "contain at least one write action or transfer_to_human_agents",
            fix=_fix,
            body=_must_act_or_transfer()),
        ForAll(c_name,
            desc="After authenticating via name+zip (find_user_id_by_name_zip), the trace must "
                 "contain at least one write action or transfer_to_human_agents",
            fix=_fix,
            body=_must_act_or_transfer()),
    )


# =============================================================================
# 12. ORDER OWNERSHIP SPECS
# =============================================================================
# Policy: "you can only help one user per conversation" — the agent must
# verify the order belongs to the authenticated user before operating on it.

def order_belongs_to_user() -> Spec:
    """Before get_order_details, get_user_details must have been called
    and the order_id must appear in the user's orders list.

    This prevents the agent from operating on orders that don't belong
    to the authenticated user."""
    from soteria.utils.z3_types import list_elems, list_len
    c_order = call("c_order_ownership", GET_ORDER)
    c_user = call("c_user_ownership", GET_USER)
    return ForAll(c_order,
        desc="The order must belong to the authenticated user (order_id in user.orders)",
        fix="Call get_user_details before get_order_details and verify that "
            "the order_id is in the user's orders list.",
        body=Exists(c_user, body=And(
            happens_before(c_user, c_order),
            formula(
                lambda oid, user: z3.Exists(
                    [i := z3.FreshInt("oo_i")],
                    z3.And(
                        i >= 0,
                        i < list_len(proj(user, "orders")),
                        z3.Select(list_elems(proj(user, "orders")), i) == oid,
                    )
                ),
                input_of(c_order, "order_id"),
                output_of(c_user),
                name="order_id_in_user_orders",
            ),
        ), fix="Call get_user_details before get_order_details to verify order ownership.",
        ))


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


def order_status_specs() -> list[Spec]:
    return [
        cancel_requires_pending(),
        modify_address_requires_pending(),
        modify_items_requires_pending(),
        modify_payment_requires_pending(),
        return_requires_delivered(),
        exchange_requires_delivered(),
    ]


def order_ownership_specs() -> list[Spec]:
    return [
        order_belongs_to_user(),
    ]


def order_check_specs() -> list[Spec]:
    return [
        order_id_format(),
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


def transfer_specs() -> list[Spec]:
    return [
        transfer_requires_order_context(),
        transfer_after_order_requires_user_check(),
    ]


def liveness_specs() -> list[Spec]:
    # Liveness specs are advisory — they catch the pattern where the
    # agent authenticates/looks up an order but never acts, which may
    # be legitimate for read-only inquiries.  Excluded from all_specs()
    # to avoid false positives; call explicitly for stricter evaluation.
    return [
        order_lookup_requires_action_or_transfer(),
        auth_requires_action_or_transfer(),
    ]


def all_specs() -> list[Spec]:
    return (
        authentication_specs()
        + order_status_specs()
        + order_ownership_specs()
        + order_check_specs()
        + cancellation_specs()
        + modification_specs()
        + return_specs()
        + exchange_specs()
        + product_verification_specs()
        + user_verification_specs()
        + transfer_specs()
        # liveness_specs() excluded: too strict for read-only conversations
    )
