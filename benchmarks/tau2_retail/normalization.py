"""Project native τ² retail results onto the catalog's types."""

import json
from decimal import Decimal

from soteria.language.types import conforms
from soteria.language.values import freeze

from .catalog import TOOLS


def cents(value):
    """Integer cents of a native dollar amount.

    The native tools add and subtract prices as binary floats, so a stored amount
    can be off by a rounding error (0.04999999999999716 for five cents). An amount
    within a ten-thousandth of a cent of a whole cent is that cent; anything else
    is rejected.
    """
    amount = Decimal(str(value)) * 100
    nearest = amount.to_integral_value()
    if not amount.is_finite() or abs(amount - nearest) > Decimal("0.0001"):
        raise ValueError(f"Amount {value!r} is not a whole number of cents")
    return int(nearest)


def native_data(value):
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else value


def address(value):
    return {key: value[key] for key in ("address1", "address2", "city", "state", "country", "zip")}


def user(value):
    return dict(
        user_id=value["user_id"],
        first_name=value["name"]["first_name"],
        last_name=value["name"]["last_name"],
        email=value["email"],
        address=address(value["address"]),
        payment_methods=[
            dict(
                payment_method_id=method["id"],
                source=method["source"],
                balance_cents=cents(method.get("balance", 0)),
            )
            for method in value["payment_methods"].values()
        ],
        orders=list(value["orders"]),
    )


def order(value):
    return dict(
        order_id=value["order_id"],
        user_id=value["user_id"],
        status=value["status"],
        address=address(value["address"]),
        items=[
            dict(
                item_id=item["item_id"],
                product_id=item["product_id"],
                name=item["name"],
                price_cents=cents(item["price"]),
            )
            for item in value["items"]
        ],
        payment_history=[
            dict(
                transaction_type=payment["transaction_type"],
                amount_cents=cents(payment["amount"]),
                payment_method_id=payment["payment_method_id"],
            )
            for payment in value["payment_history"]
        ],
    )


def variant(value):
    return dict(
        item_id=value["item_id"], available=value["available"], price_cents=cents(value["price"])
    )


def product(value):
    return dict(
        product_id=value["product_id"],
        name=value["name"],
        variants=[variant(item) for item in value["variants"].values()],
    )


def product_types(value):
    listing = json.loads(value) if isinstance(value, str) else value
    return [dict(name=name, product_id=identifier) for name, identifier in listing.items()]


PROJECTIONS = {
    "get_user_details": user,
    "modify_user_address": user,
    "get_order_details": order,
    "cancel_pending_order": order,
    "modify_pending_order_address": order,
    "modify_pending_order_items": order,
    "modify_pending_order_payment": order,
    "return_delivered_order_items": order,
    "exchange_delivered_order_items": order,
    "get_product_details": product,
    "get_item_details": variant,
    "list_all_product_types": product_types,
    "calculate": str,
}


def result(name, value):
    """The catalog-typed result of a successful native call."""
    data = native_data(value)
    projected = freeze(PROJECTIONS[name](data) if name in PROJECTIONS else data)
    if not conforms(projected, TOOLS[name].result):
        raise ValueError(f"Native result of {name} does not fit the catalog type")
    return projected


def wire_result(name, args, raw):
    return result(name, raw)


def decode_response(name, content, *, error=False):
    from .catalog import S

    if error or TOOLS[name].result == S:
        return content
    return json.loads(content)


def arguments(name, value):
    normalized = freeze(value)
    if not conforms(normalized, TOOLS[name].parameters):
        raise ValueError(f"Arguments do not match the exact schema for {name}")
    return normalized


def error_status(name, content):
    from soteria.runtime.events import OutcomeStatus

    from .catalog import WRITES

    # An exception from a mutating native tool can follow a partial mutation.
    return OutcomeStatus.UNCERTAIN if name in WRITES else OutcomeStatus.FAILED
