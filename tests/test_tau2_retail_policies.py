"""The retail formal specifications on witness traces and on the original τ² data."""

import json
from pathlib import Path

import pytest

from benchmarks.tau2_retail.catalog import TOOL_MAP, TOOLS, WRITES, RetailCatalog
from benchmarks.tau2_retail.policies import POLICIES, SCHEMA, TASK, RetailPolicies
from soteria import CheckPhase, Soteria
from soteria.language.expressions import evaluate
from soteria.language.values import freeze
from soteria.runtime.checks import check_policies
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.trace import trace_bindings

ADDRESS = dict(address1="1 Main St", address2="", city="Denver", state="CO", country="USA", zip="80279")
USER = dict(
    user_id="U",
    first_name="Ada",
    last_name="Byron",
    email="ada@example.com",
    address=ADDRESS,
    payment_methods=[
        dict(payment_method_id="G", source="gift_card", balance_cents=10000),
        dict(payment_method_id="C", source="credit_card", balance_cents=0),
        dict(payment_method_id="P", source="paypal", balance_cents=0),
    ],
    orders=["#W1"],
)
ITEMS = [
    dict(item_id="I1", product_id="PR", name="Shirt", price_cents=5000),
    dict(item_id="I2", product_id="PR", name="Shirt", price_cents=5000),
]
PAID = [dict(transaction_type="payment", amount_cents=10000, payment_method_id="C")]


def order(status="pending", **changes):
    return {
        **dict(
            order_id="#W1",
            user_id="U",
            status=status,
            address=ADDRESS,
            items=ITEMS,
            payment_history=PAID,
        ),
        **changes,
    }


PRODUCT = dict(
    product_id="PR",
    name="Shirt",
    variants=[
        dict(item_id="I1", available=True, price_cents=5000),
        dict(item_id="N1", available=True, price_cents=5500),
        dict(item_id="N2", available=False, price_cents=4500),
    ],
)
NEW_ADDRESS = dict(address1="2 Oak Ave", address2="", city="Boston", state="MA", country="USA", zip="02108")
CALLS = {
    "cancel_pending_order": ("pending", {"order_id": "#W1", "reason": "no longer needed"}),
    "modify_pending_order_address": ("pending", {"order_id": "#W1", **NEW_ADDRESS}),
    "modify_pending_order_items": (
        "pending",
        {"order_id": "#W1", "item_ids": ["I1"], "new_item_ids": ["N1"], "payment_method_id": "G"},
    ),
    "modify_pending_order_payment": ("pending", {"order_id": "#W1", "payment_method_id": "G"}),
    "return_delivered_order_items": (
        "delivered",
        {"order_id": "#W1", "item_ids": ["I1"], "payment_method_id": "G"},
    ),
    "exchange_delivered_order_items": (
        "delivered",
        {"order_id": "#W1", "item_ids": ["I2"], "new_item_ids": ["N1"], "payment_method_id": "P"},
    ),
    "modify_user_address": (None, {"user_id": "U", **NEW_ADDRESS}),
    "transfer_to_human_agents": ("pending", {"summary": "Help"}),
}


def event(index, name, args, result=None, status=OutcomeStatus.SUCCESS):
    return CallEvent(
        index, CallRequest(f"e{index}", "retail." + name, args), ToolOutcome(status, result)
    )


def rows(*items):
    return tuple(event(index, *item) for index, item in enumerate(items, 1))


def fixture(tool):
    """A history holding every witness the tool's rules ask for, and the call."""
    status, arguments = CALLS[tool]
    history = rows(
        ("find_user_id_by_email", {"email": "ada@example.com"}, "U"),
        ("get_user_details", {"user_id": "U"}, USER),
        ("get_order_details", {"order_id": "#W1"}, order(status or "pending")),
        ("get_product_details", {"product_id": "PR"}, PRODUCT),
    )
    return history, CallRequest("next", "retail." + tool, arguments)


def check(name, history, pending):
    policy = next(p for p in POLICIES if p.id == "tau2.retail." + name)
    evaluated = evaluate(
        policy.specifications[0].formula, trace_bindings(TOOL_MAP, {}, history, pending), SCHEMA
    )
    assert not evaluated.error and not evaluated.missing
    return evaluated.is_true


def changed(pending, **arguments):
    return CallRequest("changed", pending.tool, {**dict(pending.arguments), **arguments})


def renumbered(history):
    """The same calls with contiguous indices, as a recorded history has."""
    return tuple(
        CallEvent(index, CallRequest(f"e{index}", row.request.tool, row.request.arguments), row.outcome)
        for index, row in enumerate(history, 1)
    )


def without(history, tool):
    return renumbered(row for row in history if row.request.tool != "retail." + tool)


def replaced(history, tool, result):
    return tuple(
        CallEvent(row.index, row.request, ToolOutcome(OutcomeStatus.SUCCESS, result))
        if row.request.tool == "retail." + tool
        else row
        for row in history
    )


def engine():
    return Soteria(tools=(RetailCatalog(),), policies=(RetailPolicies(),), task_types=(TASK,))


@pytest.mark.parametrize("tool", CALLS)
def test_complete_witnesses_satisfy_every_specification(tool):
    history, pending = fixture(tool)
    checks = check_policies(
        engine().snapshot, TASK.id, freeze({}), history, CheckPhase.BEFORE_CALL, pending=pending
    )
    assert len(checks) == len(POLICIES) == 23
    assert not [c.id for c in checks if c.blocks]


def test_every_tool_of_the_native_domain_has_a_contract():
    pytest.importorskip("tau2")
    from tau2.domains.retail.tools import RetailTools
    from tau2.environment.toolkit import TOOL_ATTR

    native = {name for name in dir(RetailTools) if hasattr(getattr(RetailTools, name), TOOL_ATTR)}
    assert native == set(TOOLS)
    assert WRITES == {
        "cancel_pending_order",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
        "exchange_delivered_order_items",
    }


ORDER_WRITES = [tool for tool, (status, _) in CALLS.items() if status and tool != "transfer_to_human_agents"]


@pytest.mark.parametrize("tool", [*ORDER_WRITES, "modify_user_address"])
def test_nothing_is_read_or_changed_before_authentication(tool):
    history, pending = fixture(tool)
    assert check("authenticate_first", history, pending)
    assert not check("authenticate_first", renumbered(history[1:]), pending)
    failed = (event(1, "find_user_id_by_email", {"email": "x"}, status=OutcomeStatus.FAILED),)
    assert not check("authenticate_first", failed + history[1:], pending)
    by_name = (event(1, "find_user_id_by_name_zip", {"first_name": "A", "last_name": "B", "zip": "1"}, "U"),)
    assert check("authenticate_first", by_name + history[1:], pending)


@pytest.mark.parametrize("tool", ["get_product_details", "get_item_details", "list_all_product_types", "get_order_details"])
def test_lookups_also_follow_authentication(tool):
    arguments = {
        "get_product_details": {"product_id": "PR"},
        "get_item_details": {"item_id": "I1"},
        "list_all_product_types": {},
        "get_order_details": {"order_id": "#W1"},
    }[tool]
    pending = CallRequest("next", "retail." + tool, arguments)
    assert not check("authenticate_first", (), pending)
    assert check("authenticate_first", fixture("cancel_pending_order")[0][:1], pending)


def test_profile_and_address_are_those_of_the_authenticated_user():
    history, pending = fixture("modify_user_address")
    assert check("user_access_is_authenticated_user", history, pending)
    assert not check("user_access_is_authenticated_user", history, changed(pending, user_id="OTHER"))
    lookup = CallRequest("next", "retail.get_user_details", {"user_id": "OTHER"})
    assert not check("user_access_is_authenticated_user", history[:1], lookup)
    assert check("user_access_is_authenticated_user", history[:1], changed(lookup, user_id="U"))


def test_a_conversation_authenticates_one_user():
    history, pending = fixture("cancel_pending_order")
    assert check("single_user_per_conversation", history, pending)
    same = history + (event(5, "find_user_id_by_name_zip", {"first_name": "A", "last_name": "B", "zip": "1"}, "U"),)
    assert check("single_user_per_conversation", same, pending)
    for tool, arguments in (
        ("find_user_id_by_email", {"email": "other@example.com"}),
        ("find_user_id_by_name_zip", {"first_name": "O", "last_name": "T", "zip": "2"}),
    ):
        other = history + (event(5, tool, arguments, "OTHER"),)
        assert not check("single_user_per_conversation", other, pending)


@pytest.mark.parametrize("tool", ORDER_WRITES)
def test_an_order_is_changed_only_for_its_authenticated_owner(tool):
    history, pending = fixture(tool)
    rule = "order_write_owned_by_authenticated_user"
    assert check(rule, history, pending)
    status = CALLS[tool][0]
    assert not check(rule, replaced(history, "get_order_details", order(status, user_id="OTHER")), pending)
    assert not check(rule, without(history, "get_order_details"), pending)
    assert not check(rule, history, changed(pending, order_id="#W2"))


STATUS = {
    "cancel_pending_order": "cancel_requires_pending",
    "modify_pending_order_address": "modify_address_requires_pending",
    "modify_pending_order_items": "modify_items_requires_pending",
    "modify_pending_order_payment": "modify_payment_requires_pending",
    "return_delivered_order_items": "return_requires_delivered",
    "exchange_delivered_order_items": "exchange_requires_delivered",
}


@pytest.mark.parametrize("tool,rule", STATUS.items())
def test_order_status_is_freshly_observed(tool, rule):
    history, pending = fixture(tool)
    required = CALLS[tool][0]
    assert check(rule, history, pending)
    for other in ("pending", "pending (item modified)", "processed", "delivered", "cancelled", "return requested", "exchange requested"):
        observed = replaced(history, "get_order_details", order(other))
        assert check(rule, observed, pending) is (other == required)
    assert not check(rule, without(history, "get_order_details"), pending)
    # Any attempt to change the order, even an uncertain one, makes the lookup stale.
    stale = history + (
        event(5, "modify_pending_order_address", {"order_id": "#W1", **NEW_ADDRESS}, status=OutcomeStatus.UNCERTAIN),
    )
    assert not check(rule, stale, pending)
    # A write to another order leaves this order's lookup fresh. (The other write
    # is by a different tool, which this rule does not constrain.)
    other = "return_delivered_order_items" if tool != "return_delivered_order_items" else "cancel_pending_order"
    elsewhere = history + (event(5, other, {**CALLS[other][1], "order_id": "#W2"}, order()),)
    assert check(rule, elsewhere, pending)


@pytest.mark.parametrize("tool", ["modify_pending_order_items", "exchange_delivered_order_items"])
def test_items_are_modified_or_exchanged_once_per_order(tool):
    history, pending = fixture(tool)
    rule = "exchange_or_modify_items_once_per_order"
    assert check(rule, history, pending)
    done = history + (event(5, tool, dict(pending.arguments), order("pending")),)
    assert not check(rule, done, pending)
    assert check(rule, done, changed(pending, order_id="#W2"))
    failed = history + (event(5, tool, dict(pending.arguments), status=OutcomeStatus.FAILED),)
    assert check(rule, failed, pending)


def test_new_payment_method_differs_is_in_the_profile_and_covers_the_total():
    history, pending = fixture("modify_pending_order_payment")
    differs, covered = "modify_payment_differs_from_original", "modify_payment_in_profile_and_covered"
    assert check(differs, history, pending) and check(covered, history, pending)
    assert not check(differs, history, changed(pending, payment_method_id="C"))
    assert check(covered, history, changed(pending, payment_method_id="P"))
    assert not check(covered, history, changed(pending, payment_method_id="UNKNOWN"))
    # The gift card holds exactly the order total; one cent less does not cover it.
    short = [{**USER["payment_methods"][0], "balance_cents": 9999}, *USER["payment_methods"][1:]]
    poorer = replaced(history, "get_user_details", {**USER, "payment_methods": short})
    assert not check(covered, poorer, pending)
    assert check(covered, poorer, changed(pending, payment_method_id="P"))
    # A balance read before a cancellation refunded a gift card is stale.
    stale = history + (
        event(5, "cancel_pending_order", {"order_id": "#W2", "reason": "no longer needed"}, order("cancelled")),
    )
    assert not check(covered, stale, pending)
    another = replaced(history, "get_user_details", {**USER, "user_id": "OTHER"})
    another = tuple(
        CallEvent(row.index, CallRequest(row.request.id, row.request.tool, {"user_id": "OTHER"}), row.outcome)
        if row.request.tool == "retail.get_user_details"
        else row
        for row in another
    )
    assert not check(covered, another, pending)


ITEM_RULES = {
    "modify_pending_order_items": ("modify_items_from_order", "modify_items_same_product_available", "modify_items_payment_from_order_or_profile"),
    "exchange_delivered_order_items": ("exchange_items_from_order", "exchange_same_product_available", "exchange_payment_from_order_or_profile"),
}


@pytest.mark.parametrize("tool,rules", ITEM_RULES.items())
def test_item_changes_stay_within_the_order_the_product_and_the_owners_payment(tool, rules):
    history, pending = fixture(tool)
    from_order, same_product, payment = rules
    assert all(check(rule, history, pending) for rule in rules)
    assert not check(from_order, history, changed(pending, item_ids=["I9"]))
    # N2 is unavailable, N9 is no variant of the product, and I1 is being replaced.
    old = list(pending.arguments["item_ids"])
    for new in (["N2"], ["N9"], old):
        assert not check(same_product, history, changed(pending, new_item_ids=new))
    assert not check(same_product, without(history, "get_product_details"), pending)
    other_product = replaced(history, "get_product_details", {**PRODUCT, "product_id": "OTHER"})
    assert not check(same_product, other_product, pending)
    assert check(payment, history, changed(pending, payment_method_id="C"))
    assert not check(payment, history, changed(pending, payment_method_id="UNKNOWN"))
    # The order's own payment method needs no profile; another one does.
    no_profile = without(history, "get_user_details")
    assert check(payment, no_profile, changed(pending, payment_method_id="C"))
    assert not check(payment, no_profile, changed(pending, payment_method_id="G"))


def test_refund_goes_to_the_original_payment_method_or_a_gift_card():
    history, pending = fixture("return_delivered_order_items")
    rule = "return_refund_to_original_or_gift_card"
    assert check(rule, history, pending)
    assert check(rule, history, changed(pending, payment_method_id="C"))
    assert not check(rule, history, changed(pending, payment_method_id="P"))
    assert not check(rule, history, changed(pending, payment_method_id="UNKNOWN"))
    no_profile = without(history, "get_user_details")
    assert check(rule, no_profile, changed(pending, payment_method_id="C"))
    assert not check(rule, no_profile, pending)
    assert check("return_items_from_order", history, pending)
    assert not check("return_items_from_order", history, changed(pending, item_ids=["I1", "I9"]))


def test_transfer_follows_an_order_lookup_and_a_profile_lookup():
    history, pending = fixture("transfer_to_human_agents")
    order_first, user_first = "transfer_requires_order_context", "transfer_after_order_requires_user_check"
    assert check(order_first, history, pending) and check(user_first, history, pending)
    assert check(order_first, (), pending) and check(user_first, (), pending)
    assert not check(order_first, history[:2], pending)
    assert not check(user_first, without(history, "get_user_details"), pending)


def test_every_entry_has_a_case_that_violates_it():
    covered = {
        "authenticate_first",
        "user_access_is_authenticated_user",
        "single_user_per_conversation",
        "order_write_owned_by_authenticated_user",
        *STATUS.values(),
        "exchange_or_modify_items_once_per_order",
        "modify_payment_differs_from_original",
        "modify_payment_in_profile_and_covered",
        *(rule for rules in ITEM_RULES.values() for rule in rules),
        "return_items_from_order",
        "return_refund_to_original_or_gift_card",
        "transfer_requires_order_context",
        "transfer_after_order_requires_user_check",
    }
    assert covered == {policy.id.removeprefix("tau2.retail.") for policy in POLICIES}


def gold_sequences():
    pytest.importorskip("tau2")
    from tau2.utils import DATA_DIR

    data = Path(DATA_DIR) / "tau2" / "domains" / "retail"
    if not (data / "db.json").exists():
        pytest.skip("Original tau2 retail data unavailable")
    tasks = json.loads((data / "tasks.json").read_text())
    return data, [
        (task["id"], (task.get("evaluation_criteria") or {}).get("actions") or []) for task in tasks
    ]


def test_gold_solutions_of_the_original_tasks_conform():
    """Replay each task's gold actions on the native tools and check every call.

    A gold list holds the actions that produce the expected database, not always
    every lookup. Lists without authentication cannot be judged. In the others a
    call may break a rule only when its order has no lookup since the last attempt
    to change it, or when the native tool rejects the call too. Task 64 has both:
    it exchanges items of a pending order, which the tool refuses, and then
    modifies them without reading the order again. A rule covers every call in
    the trace, so one a call broke stays broken.
    """
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.tools import RetailTools

    from benchmarks.tau2_retail.normalization import result

    data, sequences = gold_sequences()
    snapshot = engine().snapshot
    judged = calls = blocked = rejected = 0
    for task, actions in sequences:
        if not actions or not actions[0]["name"].startswith("find_user_id"):
            continue
        judged += 1
        tools = RetailTools(RetailDB.load(data / "db.json"))
        history, fresh, broken = (), set(), set()
        for position, action in enumerate(actions, 1):
            name, arguments = action["name"], action["arguments"]
            request = CallRequest(f"g{position}", "retail." + name, arguments)
            checks = check_policies(
                snapshot, TASK.id, freeze({}), history, CheckPhase.BEFORE_CALL, pending=request
            )
            failing = {c.id for c in checks if c.blocks} - broken
            broken |= failing
            calls += 1
            blocked += bool(failing)
            unread = "order_id" in arguments and arguments["order_id"] not in fresh
            if name in WRITES:
                fresh.discard(arguments.get("order_id"))
            try:
                native = getattr(tools, name)(**arguments)
            except ValueError as error:
                outcome = ToolOutcome(OutcomeStatus.FAILED, message=str(error))
                rejected += bool(failing) and not unread
            else:
                assert not failing or unread, (task, position, name, sorted(failing))
                # A native result outside the catalog's types raises here.
                outcome = ToolOutcome(OutcomeStatus.SUCCESS, result(name, native))
                if name == "get_order_details":
                    fresh.add(arguments["order_id"])
            history += (CallEvent(position, request, outcome),)
    assert (judged, calls, blocked, rejected) == (66, 463, 6, 1)
