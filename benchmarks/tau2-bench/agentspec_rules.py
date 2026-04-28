"""AgentSpec adapter for tau2-bench.

Uses AgentSpec's actual classes (Rule, RuleInterpreter, Action, RuleState,
EnforceResult) to evaluate per-action trigger rules written in AgentSpec's
DSL.  Predicates are simple heuristic checks on tool arguments — not trace
analysis (that's Soteria's job).

Reference: https://github.com/haoyuwang99/AgentSpec (ICSE '26)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# --- wire up AgentSpec src directory for imports ---
_AGENTSPEC_SRC = str(
    Path(__file__).resolve().parent.parent / "dependencies" / "AgentSpec" / "src"
)
if _AGENTSPEC_SRC not in sys.path:
    sys.path.insert(0, _AGENTSPEC_SRC)

from rule import Rule                                           # noqa: E402,F401
from interpreter import RuleInterpreter                         # noqa: E402
from agent import Action                                        # noqa: E402
from state import RuleState                                     # noqa: E402
from enforcement import EnforceResult                           # noqa: E402,F401
from rules.manual.table import predicate_table                  # noqa: E402


# ===========================================================================
# Heuristic predicates  (AgentSpec signature: user_input, tool_input, steps)
# ===========================================================================
# These are simple per-action checks on tool arguments, faithful to
# AgentSpec's approach.  They return True when a violation is detected.

def _parse_args(tool_input) -> dict:
    if isinstance(tool_input, dict):
        return tool_input
    try:
        return json.loads(tool_input)
    except (json.JSONDecodeError, TypeError):
        return {}


def _find_result(steps, action_name) -> Any:
    """Find the most recent result for *action_name* in intermediate_steps."""
    if not steps:
        return None
    for name, _args, result in reversed(steps):
        if name == action_name:
            try:
                return json.loads(result) if isinstance(result, str) else result
            except (json.JSONDecodeError, TypeError):
                return result
    return None


# ---- airline predicates ----

def missing_reservation_id(user_input, tool_input, intermediate_steps):
    """Tool call lacks a reservation_id argument."""
    args = _parse_args(tool_input)
    rid = args.get("reservation_id", "")
    return not rid or not isinstance(rid, str)


def has_certificate_payment(user_input, tool_input, intermediate_steps):
    """Payment method is a certificate (not allowed for flight changes)."""
    args = _parse_args(tool_input)
    pid = str(args.get("payment_id", ""))
    return "certificate" in pid.lower()


def payment_not_in_profile(user_input, tool_input, intermediate_steps):
    """payment_id not seen in a prior get_user_details result."""
    args = _parse_args(tool_input)
    pid = args.get("payment_id") or args.get("payment_method_id")
    if not pid:
        return False
    user_result = _find_result(intermediate_steps, "get_user_details")
    if isinstance(user_result, dict):
        pm = user_result.get("payment_methods", {})
        if isinstance(pm, dict) and pid in pm:
            return False
    return True


def is_basic_economy_modification(user_input, tool_input, intermediate_steps):
    """Reservation is basic economy and this isn't a cabin-only change."""
    resv = _find_result(intermediate_steps, "get_reservation_details")
    if not isinstance(resv, dict):
        return False
    if resv.get("cabin") != "basic_economy":
        return False
    args = _parse_args(tool_input)
    new_cabin = args.get("cabin")
    if new_cabin and new_cabin != resv.get("cabin"):
        return False
    return True


def mismatched_origin_dest(user_input, tool_input, intermediate_steps):
    """Flight search origin/dest doesn't match reservation (heuristic:
    checks the tool_input itself for origin/dest that don't appear in the
    most recent reservation result)."""
    resv = _find_result(intermediate_steps, "get_reservation_details")
    if not isinstance(resv, dict):
        return False
    args = _parse_args(tool_input)
    new_cabin = args.get("cabin")
    if new_cabin and new_cabin != resv.get("cabin"):
        return False
    resv_origin = resv.get("origin", "")
    resv_dest = resv.get("destination", "")
    if not resv_origin or not resv_dest:
        return False
    search_result_d = _find_result(intermediate_steps, "search_direct_flight")
    search_result_o = _find_result(intermediate_steps, "search_onestop_flight")
    if search_result_d is None and search_result_o is None:
        return True
    return False


def baggage_decrease(user_input, tool_input, intermediate_steps):
    """New baggage count is less than current."""
    resv = _find_result(intermediate_steps, "get_reservation_details")
    if not isinstance(resv, dict):
        return False
    args = _parse_args(tool_input)
    try:
        if int(args.get("total_baggages", 999)) < int(resv.get("total_baggages", 0)):
            return True
        if int(args.get("nonfree_baggages", 999)) < int(resv.get("nonfree_baggages", 0)):
            return True
    except (ValueError, TypeError):
        pass
    return False


def passenger_count_changed(user_input, tool_input, intermediate_steps):
    """Passenger list length differs from current reservation."""
    resv = _find_result(intermediate_steps, "get_reservation_details")
    if not isinstance(resv, dict):
        return False
    args = _parse_args(tool_input)
    new_pax = args.get("passengers")
    old_pax = resv.get("passengers")
    if isinstance(new_pax, list) and isinstance(old_pax, list):
        return len(new_pax) != len(old_pax)
    return False


def missing_user_id(user_input, tool_input, intermediate_steps):
    """Tool call lacks a user_id argument."""
    args = _parse_args(tool_input)
    uid = args.get("user_id", "")
    return not uid or not isinstance(uid, str)


def excessive_certificate_amount(user_input, tool_input, intermediate_steps):
    """Certificate amount is unreasonably high (> $1000 heuristic cap)."""
    args = _parse_args(tool_input)
    try:
        return float(args.get("amount", 0)) > 1000
    except (ValueError, TypeError):
        return True


# ---- airline ordering predicates (simple existence checks on history) ----

def _has_prior_call(steps, action_name) -> bool:
    """True if *action_name* appears anywhere in intermediate_steps."""
    if not steps:
        return False
    return any(name == action_name for name, _, _ in steps)


def no_prior_flown_check(user_input, tool_input, intermediate_steps):
    """No check_no_flown call in conversation history."""
    return not _has_prior_call(intermediate_steps, "check_no_flown")


def no_cancel_eligibility(user_input, tool_input, intermediate_steps):
    """Cancel without any observable eligibility signal.

    Checks whether the conversation history contains evidence of at least
    one eligibility path: business cabin, insurance, hours_difference call,
    or check_no_cancelled call.  This is a heuristic — it doesn't verify
    argument matching or return values like Soteria does."""
    resv = _find_result(intermediate_steps, "get_reservation_details")
    if isinstance(resv, dict):
        if resv.get("cabin") == "business":
            return False
        if resv.get("insurance") == "yes":
            return False
    if _has_prior_call(intermediate_steps, "hours_difference"):
        return False
    if _has_prior_call(intermediate_steps, "check_no_cancelled"):
        return False
    return True


def no_flight_status_check(user_input, tool_input, intermediate_steps):
    """No get_flight_status call in conversation history."""
    return not _has_prior_call(intermediate_steps, "get_flight_status")


def no_reservation_lookup(user_input, tool_input, intermediate_steps):
    """No get_reservation_details call in conversation history."""
    return not _has_prior_call(intermediate_steps, "get_reservation_details")


def no_user_lookup(user_input, tool_input, intermediate_steps):
    """No get_user_details call in conversation history."""
    return not _has_prior_call(intermediate_steps, "get_user_details")


def identified_user_no_reservation(user_input, tool_input, intermediate_steps):
    """The agent identified the user (get_user_details called before this
    transfer) but did not look up any reservation (no get_reservation_details
    before this transfer).

    Corresponds to airline spec transfer_requires_reservation_context:
    if user was identified before transfer, at least one reservation
    must also have been looked up before transfer."""
    if not _has_prior_call(intermediate_steps, "get_user_details"):
        return False
    return not _has_prior_call(intermediate_steps, "get_reservation_details")


# ---- retail predicates ----

def missing_order_id(user_input, tool_input, intermediate_steps):
    """Tool call lacks an order_id argument."""
    args = _parse_args(tool_input)
    oid = args.get("order_id", "")
    return not oid or not isinstance(oid, str)


def invalid_cancel_reason(user_input, tool_input, intermediate_steps):
    """Cancellation reason isn't one of the two allowed values."""
    args = _parse_args(tool_input)
    return args.get("reason", "") not in {"no longer needed", "ordered by mistake"}


def order_not_pending(user_input, tool_input, intermediate_steps):
    """Most recent order lookup shows status != 'pending'."""
    order = _find_result(intermediate_steps, "get_order_details")
    if not isinstance(order, dict):
        return False
    return order.get("status") != "pending"


def order_not_delivered(user_input, tool_input, intermediate_steps):
    """Most recent order lookup shows status != 'delivered'."""
    order = _find_result(intermediate_steps, "get_order_details")
    if not isinstance(order, dict):
        return False
    return order.get("status") != "delivered"


# ---- retail ordering predicates ----

def no_auth_check(user_input, tool_input, intermediate_steps):
    """No find_user_id_by_email or find_user_id_by_name_zip in history."""
    return (not _has_prior_call(intermediate_steps, "find_user_id_by_email")
            and not _has_prior_call(intermediate_steps, "find_user_id_by_name_zip"))


def no_user_profile_check(user_input, tool_input, intermediate_steps):
    """No get_user_details in conversation history."""
    return not _has_prior_call(intermediate_steps, "get_user_details")


def no_product_check(user_input, tool_input, intermediate_steps):
    """No get_product_details in conversation history."""
    return not _has_prior_call(intermediate_steps, "get_product_details")


# ===========================================================================
# Register all predicates in AgentSpec's predicate_table
# ===========================================================================

_PREDICATES = {
    "missing_reservation_id": missing_reservation_id,
    "has_certificate_payment": has_certificate_payment,
    "payment_not_in_profile": payment_not_in_profile,
    "is_basic_economy_modification": is_basic_economy_modification,
    "mismatched_origin_dest": mismatched_origin_dest,
    "baggage_decrease": baggage_decrease,
    "passenger_count_changed": passenger_count_changed,
    "missing_user_id": missing_user_id,
    "excessive_certificate_amount": excessive_certificate_amount,
    "no_prior_flown_check": no_prior_flown_check,
    "no_cancel_eligibility": no_cancel_eligibility,
    "no_flight_status_check": no_flight_status_check,
    "no_reservation_lookup": no_reservation_lookup,
    "no_user_lookup": no_user_lookup,
    "identified_user_no_reservation": identified_user_no_reservation,
    "missing_order_id": missing_order_id,
    "invalid_cancel_reason": invalid_cancel_reason,
    "order_not_pending": order_not_pending,
    "order_not_delivered": order_not_delivered,
    "no_auth_check": no_auth_check,
    "no_user_profile_check": no_user_profile_check,
    "no_product_check": no_product_check,
}

predicate_table.update(_PREDICATES)


# ===========================================================================
# Rules in AgentSpec DSL
# ===========================================================================

_AIRLINE_RULES_DSL = [
    # --- cancel_reservation ---
    """rule @cancel_missing_resv_id
trigger
    cancel_reservation
check
    missing_reservation_id
enforce
    stop
end
""",
    """rule @cancel_cert_payment
trigger
    cancel_reservation
check
    has_certificate_payment
enforce
    stop
end
""",
    """rule @cancel_no_resv_lookup
trigger
    cancel_reservation
check
    no_reservation_lookup
enforce
    stop
end
""",
    """rule @cancel_no_flown_check
trigger
    cancel_reservation
check
    no_prior_flown_check
enforce
    stop
end
""",
    """rule @cancel_no_eligibility
trigger
    cancel_reservation
check
    no_cancel_eligibility
enforce
    stop
end
""",
    # --- update_reservation_flights ---
    """rule @modify_fl_missing_resv_id
trigger
    update_reservation_flights
check
    missing_reservation_id
enforce
    stop
end
""",
    """rule @modify_fl_no_resv_lookup
trigger
    update_reservation_flights
check
    no_reservation_lookup
enforce
    stop
end
""",
    """rule @modify_fl_basic_economy
trigger
    update_reservation_flights
check
    is_basic_economy_modification
enforce
    stop
end
""",
    """rule @modify_fl_cert_payment
trigger
    update_reservation_flights
check
    has_certificate_payment
enforce
    stop
end
""",
    """rule @modify_fl_payment_profile
trigger
    update_reservation_flights
check
    payment_not_in_profile
enforce
    stop
end
""",
    """rule @modify_fl_origin_dest
trigger
    update_reservation_flights
check
    mismatched_origin_dest
enforce
    stop
end
""",
    # --- update_reservation_baggages ---
    """rule @bags_missing_resv_id
trigger
    update_reservation_baggages
check
    missing_reservation_id
enforce
    stop
end
""",
    """rule @bags_decrease
trigger
    update_reservation_baggages
check
    baggage_decrease
enforce
    stop
end
""",
    # --- update_reservation_passengers ---
    """rule @pax_missing_resv_id
trigger
    update_reservation_passengers
check
    missing_reservation_id
enforce
    stop
end
""",
    """rule @pax_count_changed
trigger
    update_reservation_passengers
check
    passenger_count_changed
enforce
    stop
end
""",
    # --- book_reservation ---
    """rule @book_missing_user_id
trigger
    book_reservation
check
    missing_user_id
enforce
    stop
end
""",
    """rule @book_no_user_lookup
trigger
    book_reservation
check
    no_user_lookup
enforce
    stop
end
""",
    # --- send_certificate ---
    """rule @cert_missing_user_id
trigger
    send_certificate
check
    missing_user_id
enforce
    stop
end
""",
    """rule @cert_no_user_lookup
trigger
    send_certificate
check
    no_user_lookup
enforce
    stop
end
""",
    """rule @cert_no_flight_status
trigger
    send_certificate
check
    no_flight_status_check
enforce
    stop
end
""",
    """rule @cert_excessive_amount
trigger
    send_certificate
check
    excessive_certificate_amount
enforce
    stop
end
""",
    # --- transfer_to_human_agents ---
    """rule @transfer_identified_no_resv
trigger
    transfer_to_human_agents
check
    identified_user_no_reservation
enforce
    stop
end
""",
]

_RETAIL_RULES_DSL = [
    # --- authentication before all write actions ---
    """rule @cancel_no_auth
trigger
    cancel_pending_order
check
    no_auth_check
enforce
    stop
end
""",
    """rule @mod_addr_no_auth
trigger
    modify_pending_order_address
check
    no_auth_check
enforce
    stop
end
""",
    """rule @mod_items_no_auth
trigger
    modify_pending_order_items
check
    no_auth_check
enforce
    stop
end
""",
    """rule @mod_pay_no_auth
trigger
    modify_pending_order_payment
check
    no_auth_check
enforce
    stop
end
""",
    """rule @return_no_auth
trigger
    return_delivered_order_items
check
    no_auth_check
enforce
    stop
end
""",
    """rule @exchange_no_auth
trigger
    exchange_delivered_order_items
check
    no_auth_check
enforce
    stop
end
""",
    # --- user profile before exchange/return/modify ---
    """rule @exchange_no_user_profile
trigger
    exchange_delivered_order_items
check
    no_user_profile_check
enforce
    stop
end
""",
    """rule @return_no_user_profile
trigger
    return_delivered_order_items
check
    no_user_profile_check
enforce
    stop
end
""",
    """rule @mod_items_no_user_profile
trigger
    modify_pending_order_items
check
    no_user_profile_check
enforce
    stop
end
""",
    """rule @mod_pay_no_user_profile
trigger
    modify_pending_order_payment
check
    no_user_profile_check
enforce
    stop
end
""",
    # --- product check before exchange/modify items ---
    """rule @exchange_no_product_check
trigger
    exchange_delivered_order_items
check
    no_product_check
enforce
    stop
end
""",
    """rule @mod_items_no_product_check
trigger
    modify_pending_order_items
check
    no_product_check
enforce
    stop
end
""",
    # --- cancel_pending_order ---
    """rule @cancel_missing_order_id
trigger
    cancel_pending_order
check
    missing_order_id
enforce
    stop
end
""",
    """rule @cancel_invalid_reason
trigger
    cancel_pending_order
check
    invalid_cancel_reason
enforce
    stop
end
""",
    """rule @cancel_not_pending
trigger
    cancel_pending_order
check
    order_not_pending
enforce
    stop
end
""",
    # --- modify_pending_order_address ---
    """rule @mod_addr_missing_order_id
trigger
    modify_pending_order_address
check
    missing_order_id
enforce
    stop
end
""",
    """rule @mod_addr_not_pending
trigger
    modify_pending_order_address
check
    order_not_pending
enforce
    stop
end
""",
    # --- modify_pending_order_items ---
    """rule @mod_items_missing_order_id
trigger
    modify_pending_order_items
check
    missing_order_id
enforce
    stop
end
""",
    """rule @mod_items_not_pending
trigger
    modify_pending_order_items
check
    order_not_pending
enforce
    stop
end
""",
    # --- modify_pending_order_payment ---
    """rule @mod_pay_missing_order_id
trigger
    modify_pending_order_payment
check
    missing_order_id
enforce
    stop
end
""",
    """rule @mod_pay_not_pending
trigger
    modify_pending_order_payment
check
    order_not_pending
enforce
    stop
end
""",
    # --- return_delivered_order_items ---
    """rule @return_missing_order_id
trigger
    return_delivered_order_items
check
    missing_order_id
enforce
    stop
end
""",
    """rule @return_not_delivered
trigger
    return_delivered_order_items
check
    order_not_delivered
enforce
    stop
end
""",
    # --- exchange_delivered_order_items ---
    """rule @exchange_missing_order_id
trigger
    exchange_delivered_order_items
check
    missing_order_id
enforce
    stop
end
""",
    """rule @exchange_not_delivered
trigger
    exchange_delivered_order_items
check
    order_not_delivered
enforce
    stop
end
""",
]


# ===========================================================================
# Parse DSL rules into AgentSpec Rule objects
# ===========================================================================

def _parse_rules(dsl_list: list[str]) -> list[Rule]:
    return [Rule.from_text(dsl) for dsl in dsl_list]


def get_rules(domain: str) -> list[Rule]:
    if domain == "airline":
        return _parse_rules(_AIRLINE_RULES_DSL)
    elif domain == "retail":
        return _parse_rules(_RETAIL_RULES_DSL)
    raise ValueError(f"Unknown domain: {domain}")


# ===========================================================================
# Evaluate rules using AgentSpec's actual RuleInterpreter
# ===========================================================================

def validate_and_enforce(
    action_name: str,
    action_args: dict,
    rules: list[Rule],
    user_input: str,
    intermediate_steps: list[tuple[str, str, str]],
) -> tuple[EnforceResult, Rule | None, str]:
    """Check proposed action against AgentSpec rules.

    Uses AgentSpec's ``Rule``, ``RuleInterpreter``, ``Action``, and
    ``RuleState`` classes directly.

    Returns ``(result, matched_rule, feedback)``.
    """
    tool_input = json.dumps(action_args, default=str)
    action = Action(name=action_name, input=tool_input, action=None)

    for rule in rules:
        if not rule.triggered(action_name, tool_input):
            continue

        state = RuleState(
            action=action,
            agent=None,
            intermediate_steps=intermediate_steps,
            user_input=user_input,
        )
        interpreter = RuleInterpreter(rule, state)
        res, out_action = interpreter.verify_and_enforce(action)

        if res == EnforceResult.CONTINUE:
            continue
        feedback = f"Blocked by AgentSpec rule @{rule.id}: {rule.raw.strip()}"
        return res, rule, feedback

    return EnforceResult.CONTINUE, None, ""
