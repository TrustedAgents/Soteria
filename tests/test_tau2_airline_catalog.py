from decimal import Decimal

import pytest

from benchmarks.tau2_airline.catalog import TOOLS
from benchmarks.tau2_airline.normalization import arguments, cents, decode_response, result
from soteria.runtime.checks import check_outcome, check_precondition
from soteria.runtime.events import OutcomeStatus, ToolOutcome


def test_money_normalization_is_exact_and_rejects_unrepresentable_values():
    assert cents(12.34) == 1234 and cents(Decimal("12.340")) == 1234
    for value in ("NaN", "Infinity", "0.001"):
        with pytest.raises(ValueError):
            cents(value)


def test_native_scalar_serialization_is_decoded_according_to_tool_schema():
    assert decode_response("calculate", "2") == "2"
    assert decode_response("get_flight_status", "cancelled") == "cancelled"
    assert decode_response("check_no_flown", '"True"') is True
    assert decode_response("check_no_cancelled", '"False"') is False
    assert decode_response("hours_difference", '"1.5"') == 1.5
    with pytest.raises(ValueError):
        decode_response("check_no_flown", '"yes"')


def test_time_projection_uses_seconds_and_checks_native_observation():
    args = arguments(
        "hours_difference", {"date_from": "2024-05-14T15:00:01", "date_to": "2024-05-15T15:00:00"}
    )
    assert result("hours_difference", args, 86399 / 3600) == 86399
    with pytest.raises(ValueError):
        result("hours_difference", args, 24)


def test_payment_types_and_keys_come_from_observed_profile():
    args = arguments("get_user_details", {"user_id": "U"})
    observed = result(
        "get_user_details",
        args,
        {
            "user_id": "U",
            "membership": "regular",
            "reservations": [],
            "payment_methods": {
                "arbitrary-id": {"id": "arbitrary-id", "source": "gift_card", "amount": 1.25}
            },
        },
    )
    assert observed["payment_methods"][0]["balance_cents"] == 125
    assert observed["payment_methods"][0]["source"] == "gift_card"
    assert not any(
        check.blocks
        for check in check_outcome(
            TOOLS["get_user_details"], args, ToolOutcome(OutcomeStatus.SUCCESS, observed)
        )
    )


def test_search_contract_rejects_wrong_route_and_keeps_flight_dates():
    args = arguments(
        "search_onestop_flight", {"origin": "SFO", "destination": "JFK", "date": "2024-05-16"}
    )
    value = [
        [
            {"flight_number": "A", "date": "2024-05-16", "origin": "SFO", "destination": "DEN"},
            {"flight_number": "B", "date": "2024-05-17", "origin": "DEN", "destination": "JFK"},
        ]
    ]
    observed = result("search_onestop_flight", args, value)
    assert observed["itineraries"][0]["flights"][1]["date"] == "2024-05-17"
    value[0][-1]["destination"] = "BOS"
    invalid = result("search_onestop_flight", args, value)
    assert any(
        check.blocks
        for check in check_outcome(
            TOOLS["search_onestop_flight"], args, ToolOutcome(OutcomeStatus.SUCCESS, invalid)
        )
    )


def test_schema_does_not_coerce_bool_to_money_or_drop_extra_arguments():
    for values in ({"user_id": "U", "amount": True}, {"user_id": "U", "amount": 100, "ignored": 1}):
        with pytest.raises(ValueError):
            arguments("send_certificate", values)
    args = arguments("send_certificate", {"user_id": "U", "amount": 0})
    assert check_precondition(TOOLS["send_certificate"], args).blocks


@pytest.mark.parametrize(
    "segments",
    [
        [],
        [
            {"flight_number": "A", "origin": "SFO", "destination": "DEN"},
            {"flight_number": "B", "date": "2024-05-16", "origin": "DEN", "destination": "JFK"},
        ],
        [
            {"flight_number": "A", "date": "2024-05-16", "origin": "SFO", "destination": "DEN"},
            {"flight_number": "B", "date": "2024-05-16", "origin": "LAX", "destination": "JFK"},
        ],
        [
            {"flight_number": "A", "date": "2024-05-16", "origin": "SFO", "destination": "DEN"},
            {"flight_number": "A", "date": "2024-05-16", "origin": "DEN", "destination": "JFK"},
        ],
    ],
)
def test_normalization_does_not_invent_missing_dates_or_connect_disconnected_segments(segments):
    args = arguments(
        "search_onestop_flight", {"origin": "SFO", "destination": "JFK", "date": "2024-05-16"}
    )
    with pytest.raises((ValueError, KeyError)):
        result("search_onestop_flight", args, [segments])


def test_normalization_preserves_alternative_itinerary_boundaries():
    from test_tau2_airline_policies import ALTERNATIVE, CONNECTING

    args = arguments(
        "search_onestop_flight", {"origin": "SFO", "destination": "JFK", "date": "2024-05-16"}
    )
    value = result("search_onestop_flight", args, [CONNECTING, ALTERNATIVE])
    assert len(value["itineraries"]) == 2
    assert value["itineraries"][0]["segments"][1]["origin"] == "DEN"
    assert value["itineraries"][0]["flights"][1]["date"] == "2024-05-17"


@pytest.mark.parametrize("tool", ["book_reservation", "update_reservation_flights"])
def test_write_result_contract_rejects_a_different_actual_flight_list(tool):
    from test_tau2_airline_policies import RESERVATION, fixture

    from soteria.language.values import freeze

    _, request = fixture(tool)
    value = freeze({**RESERVATION, "flights": [{"flight_number": "OTHER", "date": "2024-05-16"}]})
    checks = check_outcome(
        TOOLS[tool], request.arguments, ToolOutcome(OutcomeStatus.SUCCESS, value)
    )
    assert any(check.blocks for check in checks)


def test_search_contract_rejects_forged_projection_and_route_metadata():
    from copy import deepcopy

    from test_tau2_airline_policies import CONNECTING

    from soteria.language.values import freeze, thaw

    args = arguments(
        "search_onestop_flight", {"origin": "SFO", "destination": "JFK", "date": "2024-05-16"}
    )
    valid = thaw(result("search_onestop_flight", args, [CONNECTING]))
    for field, value in (
        ("flights", [{"flight_number": "OTHER", "date": "2024-05-16"}]),
        ("origin", "PHL"),
        ("destination", "LGA"),
    ):
        invalid = deepcopy(valid)
        invalid["itineraries"][0][field] = value
        checks = check_outcome(
            TOOLS["search_onestop_flight"],
            args,
            ToolOutcome(OutcomeStatus.SUCCESS, freeze(invalid)),
        )
        assert any(check.blocks for check in checks)
