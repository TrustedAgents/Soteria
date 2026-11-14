import os

import pytest
from test_tau2_airline_policies import OBSERVED
from test_tau2_airline_policies import RESERVATION as NORMALIZED_RESERVATION

from benchmarks.tau2_airline.bridge import Bridge, make_engine

RESERVATION = {**NORMALIZED_RESERVATION, "flights": OBSERVED}

pytestmark = pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")


@pytest.fixture
def bridge():
    saved = []
    instance = Bridge(make_engine(), lambda kind, value: saved.append((kind, value)))
    instance.saved = saved
    return instance


def dispatch(bridge):
    view = bridge.view()
    assert len(view["actions"]) == 1
    return bridge.dispatch(view["actions"][0]["id"])


def test_external_ticket_is_saved_before_dispatch_and_duplicate_or_wrong_replies_fail(bridge):
    proof = bridge.propose(
        source='def run() -> bool:\n    x = tool("airline.calculate", expression="1+1")\n    return True\n'
    )
    assert proof["proved"], proof
    request = dispatch(bridge)
    assert bridge.saved[-1][0] == "checkpoint"
    assert bridge.saved[-1][1]["state"]["pending"]["request"]["id"] == request.id
    with pytest.raises(ValueError, match="pending"):
        bridge.dispatch("already_pending")
    with pytest.raises(ValueError, match="match"):
        bridge.observe("wrong", "2")
    bridge.observe(request.id, "2")
    assert bridge.session.before_finish().allowed
    with pytest.raises(ValueError, match="match"):
        bridge.observe(request.id, "2")
    assert len(bridge.session.history) == 1


def test_nondeterministic_frontiers_consume_only_one_native_event(bridge):
    proof = bridge.propose(
        source="""def run() -> bool:
    with choose():
        with option(True):
            x = tool("airline.calculate", expression="1+1")
            y = tool("airline.calculate", expression="2+2")
        with option(True):
            x = tool("airline.calculate", expression="1+1")
            y = tool("airline.calculate", expression="3+3")
    return True
"""
    )
    assert proof["proved"], proof
    request = dispatch(bridge)
    bridge.observe(request.id, "2")
    assert not bridge.session.before_finish().allowed
    assert len(bridge.session.frontier.configurations) == 2
    view = bridge.view()
    assert len(view["actions"]) == 2
    request = bridge.dispatch(view["actions"][0]["id"])
    bridge.observe(request.id, "4")
    assert bridge.session.before_finish().allowed
    assert len(bridge.session.history) == 2


def test_failed_native_write_is_uncertain_and_cannot_be_replanned_away(bridge):
    proof = bridge.propose(
        source="""def run() -> bool:
    r = tool("airline.get_reservation_details", reservation_id="R")
    if r.status == "" and r.cabin == "business" and len(r.flights) > 0:
        unflown = tool("airline.check_no_flown", flights=r.flights)
        if unflown:
            cancelled = tool("airline.cancel_reservation", reservation_id=r.reservation_id)
    return True
"""
    )
    assert proof["proved"], proof
    request = dispatch(bridge)
    bridge.observe(request.id, RESERVATION)
    request = dispatch(bridge)
    bridge.observe(request.id, True)
    request = dispatch(bridge)
    with pytest.raises(ValueError, match="stopped"):
        bridge.observe(request.id, "Failed after a partial update", error=True)
    assert bridge.session.history[-1].outcome.status.value == "uncertain"
    with pytest.raises(ValueError, match="reconciliation"):
        bridge.propose(source="def run() -> bool:\n    return True\n")
    assert len(bridge.session.history) == 3


def test_unproved_plan_never_installs_or_dispatches(bridge):
    proof = bridge.propose(
        source='def run() -> bool:\n    x = tool("airline.cancel_reservation", reservation_id="R")\n    return True\n'
    )
    assert not proof["proved"]
    assert not bridge.view()["actions"]
    assert bridge.session.history == ()


def test_reusable_observation_plan_is_proved_and_uses_all_observations(bridge):
    proof = bridge.propose(plan_id="airline.inspect_reservation", bindings={"reservation_id": "R"})
    assert proof["proved"], proof
    for expected, output in (
        ("get_reservation_details", RESERVATION),
        ("check_no_flown", True),
        ("check_no_cancelled", True),
        ("hours_difference", 1),
    ):
        request = dispatch(bridge)
        assert request.tool == "airline." + expected
        bridge.observe(request.id, output)
    assert bridge.session.before_finish().allowed
    assert bridge.session.history[-1].outcome.result == 3600
