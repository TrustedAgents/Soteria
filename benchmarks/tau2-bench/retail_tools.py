"""Tool setup for the tau2-bench retail domain.

Mirrors the structure of ``tools.py`` (airline domain).
"""
from tau2.domains.retail.tools import *
from tau2.environment.toolkit import TOOL_ATTR, MUTATES_STATE_ATTR
from soteria.utils.compile import ToolRegistry, tool_def_from_callable
from typing import Literal


# ---------------------------------------------------------------------------
# Contracts for retail tools
# ---------------------------------------------------------------------------

RETAIL_CONTRACTS: dict[str, dict[str, str | Literal["true"]]] = {
    "cancel_pending_order": {
        "pre": (
            "order_id != ''"
            " AND (reason == 'no longer needed' OR reason == 'ordered by mistake')"
        ),
        "post": (
            "$__result__.order_id == order_id"
            " AND $__result__.status == 'cancelled'"
        ),
    },
    "exchange_delivered_order_items": {
        "pre": (
            "order_id != ''"
            " AND seq_len(item_ids) >= 1"
            " AND seq_len(new_item_ids) >= 1"
            " AND seq_len(item_ids) == seq_len(new_item_ids)"
            " AND payment_method_id != ''"
        ),
        "post": (
            "$__result__.order_id == order_id"
            " AND $__result__.status == 'exchange requested'"
        ),
    },
    "find_user_id_by_email": {
        "pre": "email != ''",
        "post": "true",
    },
    "find_user_id_by_name_zip": {
        "pre": "first_name != '' AND last_name != '' AND zip != ''",
        "post": "true",
    },
    "get_order_details": {
        "pre": "order_id != ''",
        "post": "$__result__.order_id == order_id",
    },
    "get_product_details": {
        "pre": "product_id != ''",
        "post": "true",
    },
    "get_item_details": {
        "pre": "item_id != ''",
        "post": "$__result__.item_id == item_id",
    },
    "get_user_details": {
        "pre": "user_id != ''",
        "post": "$__result__.user_id == user_id",
    },
    "list_all_product_types": {
        "pre": "true",
        "post": "true",
    },
    "modify_pending_order_address": {
        "pre": (
            "order_id != ''"
            " AND address1 != ''"
            " AND city != ''"
            " AND state != ''"
            " AND country != ''"
            " AND zip != ''"
        ),
        "post": "$__result__.order_id == order_id",
    },
    "modify_pending_order_items": {
        "pre": (
            "order_id != ''"
            " AND seq_len(item_ids) >= 1"
            " AND seq_len(new_item_ids) >= 1"
            " AND seq_len(item_ids) == seq_len(new_item_ids)"
            " AND payment_method_id != ''"
        ),
        "post": (
            "$__result__.order_id == order_id"
            " AND $__result__.status == 'pending (item modified)'"
        ),
    },
    "modify_pending_order_payment": {
        "pre": "order_id != '' AND payment_method_id != ''",
        "post": "$__result__.order_id == order_id",
    },
    "modify_user_address": {
        "pre": (
            "user_id != ''"
            " AND address1 != ''"
            " AND city != ''"
            " AND state != ''"
            " AND country != ''"
            " AND zip != ''"
        ),
        "post": "$__result__.user_id == user_id",
    },
    "return_delivered_order_items": {
        "pre": (
            "order_id != ''"
            " AND seq_len(item_ids) >= 1"
            " AND payment_method_id != ''"
        ),
        "post": (
            "$__result__.order_id == order_id"
            " AND $__result__.status == 'return requested'"
        ),
    },
    "calculate": {
        "pre": "expression != ''",
        "post": "true",
    },
    "transfer_to_human_agents": {
        "pre": "summary != ''",
        "post": "true",
    },
}


def setup_retail_tools(tool_registry: ToolRegistry):
    """Register all retail tools into *tool_registry*.

    Returns ``(tool_defs, reset_retail_db)`` — same interface as
    ``setup_airline_tools``.
    """
    from tau2.domains.retail.utils import RETAIL_DB_PATH
    from tau2.domains.retail.data_model import RetailDB

    retail = RetailTools(RetailDB.load(RETAIL_DB_PATH))

    def reset_retail_db() -> None:
        """Reload the retail database from disk."""
        nonlocal retail
        retail.db = RetailDB.load(RETAIL_DB_PATH)

    all_tools = [
        tool for tool in dir(retail)
        if hasattr(getattr(retail, tool), TOOL_ATTR)
    ]

    defs = {}
    for tool in all_tools:
        tool_fn = getattr(retail, tool)
        contract = RETAIL_CONTRACTS.get(tool, {})
        ms = getattr(tool_fn, MUTATES_STATE_ATTR, False)
        tool_def = tool_def_from_callable(
            tool_fn,
            tool_registry,
            pre=contract.get("pre"),
            post=contract.get("post"),
            mutates_state=ms,
        )
        defs[tool] = tool_def

    return defs, reset_retail_db
