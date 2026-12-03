import json
import os
from pathlib import Path

import pytest

pytest.importorskip("tau2")
from tau2.data_model.message import UserMessage
from tau2.utils import DATA_DIR

from benchmarks.tau2_airline.agent import Agent, State
from benchmarks.tau2_airline.bridge import make_engine
from benchmarks.tau2_airline.catalog import TOOLS
from benchmarks.tau2_airline.evaluate import audit
from benchmarks.tau2_airline.native import environment
from benchmarks.tau2_airline.recording import Recorder, read_journal


class Scripted:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, **kwargs):
        choices = [
            {"plan_id": "airline.inspect_reservation", "bindings": {"reservation_id": "EHGLP3"}},
            {"message": "I have checked your reservation."},
        ]
        choice = choices[self.calls]
        self.calls += 1
        return {"choices": [{"message": {"content": json.dumps(choice)}}]}


def test_record_pages_and_scalar_retrieval_cover_the_live_decision_shape():
    agent = object.__new__(Agent)
    evidence = dict(
        event=1,
        tool="airline.get_reservation_details",
        arguments={"reservation_id": "R"},
        raw={"insurance": "no"},
        normalized={"insurance": "no", "passengers": [], "total_baggages": 2},
        status="success",
    )
    state = State(events=[evidence])
    page = agent.retrieve({"event": 1, "path": [], "offset": 0, "limit": 5}, state)
    assert page["value"]["normalized"] == evidence["normalized"]
    assert page["total"] == 6 and page["next_offset"] == 5
    assert (
        agent.retrieve({"event": 1, "path": ["normalized"], "offset": 0, "limit": 20}, state)[
            "value"
        ]
        == evidence["normalized"]
    )
    assert agent.retrieve(
        {"event": 1, "path": ["normalized", "total_baggages"], "offset": 0, "limit": 5}, state
    ) == {"value": 2, "complete": True}
    with pytest.raises(ValueError, match="scalar"):
        agent.retrieve(
            {"event": 1, "path": ["normalized", "total_baggages"], "offset": 1, "limit": 5}, state
        )


@pytest.mark.parametrize("number", [1, 2])
def test_ranking_rejects_failed_or_unknown_observations(number):
    agent = object.__new__(Agent)
    state = State(events=[{"status": "failed", "raw": [1]}])
    with pytest.raises(ValueError, match="no successful result"):
        agent.rank({"sources": [{"event": number, "path": [], "by": []}]}, state)


@pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")
def test_native_wire_roundtrip_executes_four_plan_steps_with_two_model_decisions(tmp_path):
    data = Path(DATA_DIR) / "tau2" / "domains" / "airline"
    if not (data / "db.json").exists():
        pytest.skip("Original tau2 airline data unavailable")
    save = Recorder(tmp_path)
    env = environment(data, save=save)
    assert set(TOOLS) == {t.name for t in env.get_tools()}
    env.set_state(None, None, [])
    model = Scripted()
    agent = Agent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        engine=make_engine(),
        transport=model,
        save=save,
    )
    state = agent.get_init_state()
    message = UserMessage(role="user", content="Please inspect reservation EHGLP3.")
    for _ in range(5):
        reply, state = agent.generate_next_message(message, state)
        if reply.tool_calls:
            assert len(reply.tool_calls) == 1
            message = env.get_response(reply.tool_calls[0])
        else:
            assert reply.content == "I have checked your reservation."
            break
    assert model.calls == 2
    assert len(agent.bridge.session.history) == 4
    assert agent.bridge.session.before_finish().allowed
    rows = list(read_journal(tmp_path / "journal.jsonl"))
    score = audit(rows)
    assert score["conformance"] is True, score
    corrupted = json.loads(json.dumps(rows))
    next(r for r in corrupted if r["kind"] == "event")["value"]["outcome"]["result"]["user_id"] = (
        "wrong-user"
    )
    assert audit(corrupted)["conformance"] is False
    assert audit([r for r in rows if r["kind"] != "native_reply"])["conformance"] is None


def test_native_matching_clt_mco_search_cannot_authorize_phl_lga_change():
    """The native tool itself accepts this mutation; the host must block it first."""
    from copy import deepcopy

    from tau2.domains.airline.data_model import FlightDB

    from benchmarks.tau2_airline.native import AirlineChecks
    from benchmarks.tau2_airline.normalization import result
    from benchmarks.tau2_airline.policies import TASK
    from soteria.authoring import parse_plan
    from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome

    data = Path(DATA_DIR) / "tau2" / "domains" / "airline" / "db.json"
    if not data.exists():
        pytest.skip("Original tau2 airline data unavailable")
    native = AirlineChecks(FlightDB.load(data))
    reservation = native.get_reservation_details("VAAOXJ")
    assert (reservation.origin, reservation.destination) == ("CLT", "MCO")
    assert (native.db.flights["HAT001"].origin, native.db.flights["HAT001"].destination) == (
        "PHL",
        "LGA",
    )
    session = make_engine().start_session(TASK.id, {})
    session.install_unverified_plan(
        parse_plan("def run() -> bool:\n    return True\n", plan_id="native.route").plan, {}
    )
    for index, (name, args) in enumerate(
        (
            ("get_user_details", {"user_id": reservation.user_id}),
            ("get_reservation_details", {"reservation_id": reservation.reservation_id}),
            ("search_direct_flight", {"origin": "CLT", "destination": "MCO", "date": "2024-05-16"}),
        ),
        1,
    ):
        request = CallRequest(str(index), "airline." + name, args)
        authorization = session.before_call(request)
        assert authorization.allowed, authorization.checks
        observed = result(name, request.arguments, getattr(native, name)(**args))
        feedback = session.after_call(
            authorization.ticket, ToolOutcome(OutcomeStatus.SUCCESS, observed)
        )
        assert not [c for c in feedback.checks if c.blocks]
    args = dict(
        reservation_id="VAAOXJ",
        cabin=reservation.cabin,
        flights=[dict(flight_number="HAT001", date="2024-05-16")],
        payment_id="credit_card_1052991",
    )
    before = deepcopy(native.db.model_dump(mode="json"))
    authorization = session.before_call(
        CallRequest("wrong-route", "airline.update_reservation_flights", args)
    )
    assert not authorization.allowed
    assert any(
        c.id == "tau2.modify_flights_same_origin_dest.spec" and c.blocks
        for c in authorization.checks
    )
    assert native.db.model_dump(mode="json") == before
    # Confirm the fixture is a real native mutation, not an invalid flight ID.
    output = native.update_reservation_flights(**args)
    assert (output.flights[0].origin, output.flights[0].destination) == ("PHL", "LGA")
    with pytest.raises(ValueError, match="origin"):
        result("update_reservation_flights", args, output)


USER = "mei_hernandez_8984"
CARD, GIFT, CERTIFICATE = "credit_card_6082923", "gift_card_5309492", "certificate_7502997"
BOOKED = "R9QDGB"  # Economy, three passengers, paid by CARD.
OPEN, LANDED = ("HAT001", "2024-05-16"), ("HAT001", "2024-05-01")


def _booking(db, **changes):
    price = db.flights[OPEN[0]].dates[OPEN[1]].prices["economy"]
    return {
        "user_id": USER,
        "origin": "PHL",
        "destination": "LGA",
        "flight_type": "one_way",
        "cabin": "economy",
        "flights": [{"flight_number": OPEN[0], "date": OPEN[1]}],
        "passengers": [{"first_name": "A", "last_name": "B", "dob": "1990-01-01"}],
        "payment_methods": [{"payment_id": CARD, "amount": price}],
        "total_baggages": 0,
        "nonfree_baggages": 0,
        "insurance": "no",
        **changes,
    }


def _flights(db, **changes):
    kept = [
        {"flight_number": f.flight_number, "date": f.date} for f in db.reservations[BOOKED].flights
    ]
    return {
        "reservation_id": BOOKED,
        "cabin": "economy",
        "flights": kept,
        "payment_id": CARD,
        **changes,
    }


def _baggages(db, **changes):
    return {
        "reservation_id": BOOKED,
        "total_baggages": 1,
        "nonfree_baggages": 1,
        "payment_id": CARD,
        **changes,
    }


def _flight(number, date):
    return [{"flight_number": number, "date": date}]


def _no_seats(db):
    db.flights[OPEN[0]].dates[OPEN[1]].available_seats["economy"] = 0


def _no_user(db):
    del db.users[USER]


def _overdrawn(db):
    db.users[USER].payment_methods[GIFT].amount = -1


def _three_bookings(db):
    for identifier in ("HATHAT", "HATHAU", "HATHAV"):
        db.reservations[identifier] = db.reservations[BOOKED]


def _three_certificates(db):
    methods = db.users[USER].payment_methods
    for number in (3221322, 3221323, 3221324):
        methods[f"certificate_{number}"] = methods[CERTIFICATE]


# (tool, argument builder, changes, setup before the measured call, audited pattern index)
REJECTIONS = [
    ("book_reservation", _booking, {"user_id": "nobody"}, None, 0),
    ("book_reservation", _booking, {}, _three_bookings, 1),
    ("book_reservation", _booking, {"flights": _flight("NOFLIGHT", OPEN[1])}, None, 2),
    ("book_reservation", _booking, {"flights": _flight(OPEN[0], "2030-01-01")}, None, 3),
    ("book_reservation", _booking, {"flights": _flight(*LANDED)}, None, 4),
    ("book_reservation", _booking, {}, _no_seats, 5),
    (
        "book_reservation",
        _booking,
        {"payment_methods": [{"payment_id": "credit_card_0", "amount": 1}]},
        None,
        6,
    ),
    (
        "book_reservation",
        _booking,
        {"payment_methods": [{"payment_id": GIFT, "amount": 100000}]},
        None,
        7,
    ),
    (
        "book_reservation",
        _booking,
        {"payment_methods": [{"payment_id": CARD, "amount": 1}]},
        None,
        8,
    ),
    ("cancel_reservation", lambda db, **c: c, {"reservation_id": "NOPE00"}, None, 0),
    ("send_certificate", lambda db, **c: c, {"user_id": "nobody", "amount": 50}, None, 0),
    (
        "send_certificate",
        lambda db, **c: c,
        {"user_id": USER, "amount": 50},
        _three_certificates,
        1,
    ),
    ("update_reservation_baggages", _baggages, {"reservation_id": "NOPE00"}, None, 0),
    ("update_reservation_baggages", _baggages, {}, _no_user, 1),
    ("update_reservation_baggages", _baggages, {"payment_id": "credit_card_0"}, None, 2),
    ("update_reservation_baggages", _baggages, {"payment_id": CERTIFICATE}, None, 3),
    (
        "update_reservation_baggages",
        _baggages,
        {"payment_id": GIFT, "total_baggages": 10, "nonfree_baggages": 10},
        None,
        4,
    ),
    ("update_reservation_flights", _flights, {"reservation_id": "NOPE00"}, None, 0),
    ("update_reservation_flights", _flights, {}, _no_user, 1),
    ("update_reservation_flights", _flights, {"flights": _flight("NOFLIGHT", OPEN[1])}, None, 2),
    ("update_reservation_flights", _flights, {"flights": _flight(OPEN[0], "2030-01-01")}, None, 3),
    ("update_reservation_flights", _flights, {"flights": _flight(*LANDED)}, None, 4),
    ("update_reservation_flights", _flights, {"flights": _flight(*OPEN)}, _no_seats, 5),
    ("update_reservation_flights", _flights, {"payment_id": "credit_card_0"}, None, 6),
    ("update_reservation_flights", _flights, {"payment_id": CERTIFICATE}, None, 7),
    ("update_reservation_flights", _flights, {"payment_id": GIFT}, _overdrawn, 8),
    (
        "update_reservation_passengers",
        lambda db, **c: c,
        {"reservation_id": "NOPE00", "passengers": []},
        None,
        0,
    ),
    (
        "update_reservation_passengers",
        lambda db, **c: c,
        {"reservation_id": BOOKED, "passengers": []},
        None,
        1,
    ),
]


def _native():
    data = Path(DATA_DIR) / "tau2" / "domains" / "airline"
    if not (data / "db.json").exists():
        pytest.skip("Original tau2 airline data unavailable")
    return environment(data)


def _call(env, name, arguments):
    from tau2.data_model.message import ToolCall

    return env.get_response(
        ToolCall(id="write", name=name, arguments=arguments, requestor="assistant")
    )


def test_write_error_audit_covers_every_pattern_and_the_audited_native_source():
    import hashlib
    import inspect

    import tau2.domains.airline.tools as native_tools

    from benchmarks.tau2_airline.catalog import WRITES
    from benchmarks.tau2_airline.normalization import AUDITED_NATIVE_TOOLS, REJECTED_WRITES

    source = Path(inspect.getsourcefile(native_tools)).read_bytes()
    # A changed native tool may raise an audited message after a database change.
    assert hashlib.sha256(source).hexdigest() == AUDITED_NATIVE_TOOLS, "Repeat the audit"
    assert set(REJECTED_WRITES) == WRITES
    exercised = {(name, index) for name, _, _, _, index in REJECTIONS}
    assert exercised == {
        (name, index) for name, patterns in REJECTED_WRITES.items() for index in range(len(patterns))
    }


@pytest.mark.parametrize(
    "name, build, changes, setup, pattern",
    REJECTIONS,
    ids=[f"{name}-{index}" for name, _, _, _, index in REJECTIONS],
)
def test_audited_native_write_rejections_leave_the_database_unchanged(
    name, build, changes, setup, pattern
):
    from benchmarks.tau2_airline.normalization import (
        REJECTED_WRITES,
        error_status,
        rejected_write,
    )
    from soteria.runtime.events import OutcomeStatus

    env = _native()
    db = env.tools.db
    if setup is not None:
        setup(db)
    before = db.get_hash()
    reply = _call(env, name, build(db, **changes))
    assert reply.error, reply.content
    assert rejected_write(name, reply.content) is not None, reply.content
    # The intended error path was reached, not an earlier one.
    import re

    assert re.fullmatch(REJECTED_WRITES[name][pattern], reply.content.removeprefix("Error: "))
    assert error_status(name, reply.content) == OutcomeStatus.FAILED
    assert db.get_hash() == before


def test_native_booking_error_after_a_partial_update_stays_uncertain():
    from benchmarks.tau2_airline.normalization import error_status
    from soteria.runtime.events import OutcomeStatus

    env = _native()
    db = env.tools.db
    price = db.flights[OPEN[0]].dates[OPEN[1]].prices["economy"]
    assert price <= 500  # Two parts must each fit the 250 certificate.
    # Both rows pass validation; the first consumes the certificate, the second
    # then fails to find it. The user's certificate is gone and nothing was booked.
    twice = [
        {"payment_id": CERTIFICATE, "amount": price // 2},
        {"payment_id": CERTIFICATE, "amount": price - price // 2},
    ]
    before = db.get_hash()
    reply = _call(env, "book_reservation", _booking(db, payment_methods=twice))
    assert reply.error
    assert db.get_hash() != before
    assert CERTIFICATE not in db.users[USER].payment_methods
    assert error_status("book_reservation", reply.content) == OutcomeStatus.UNCERTAIN
