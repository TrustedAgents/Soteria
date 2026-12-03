"""Replay five alternative decisions on private copies of the November airline sample."""

import argparse
import json
from pathlib import Path

from tau2.data_model.message import ToolCall

from benchmarks.tau2_airline.bridge import Bridge, shared_engine
from benchmarks.tau2_airline.catalog import WRITES
from benchmarks.tau2_airline.evaluate import audit
from benchmarks.tau2_airline.native import environment
from benchmarks.tau2_airline.normalization import decode_response, flight_infos
from benchmarks.tau2_airline.policies import TASK
from benchmarks.tau2_airline.recording import read_journal
from soteria.language.values import freeze, thaw
from soteria.runtime.checkpoints import SessionCheckpoint

AUDIT_ROWS = {
    "initial_database",
    "database_after_write",
    "authorization",
    "event",
    "native_call",
    "native_reply",
}


class Branch:
    """Restore all committed calls and the latest session checkpoint before a proposal."""

    def __init__(self, run, task, before, prior_writes=0):
        self.directory = run / "tasks" / str(task)
        self.rows, self.evidence, self.plans = [], [], []
        checkpoint = None
        database = None
        proposals = 0
        for row in read_journal(self.directory / "journal.jsonl"):
            kind, value = row["kind"], row["value"]
            if kind == "proposal":
                if value["number"] == before:
                    break
                proposals += 1
            elif kind == "checkpoint":
                checkpoint = value
            elif kind == "agent_evidence":
                self.evidence.append(value)
            if kind == "initial_database":
                database = value
            elif kind == "database_after_write":
                database = value["database"]
            self.record(kind, value)
        else:
            assert before is None
        engine = shared_engine()
        self.bridge = Bridge(engine, self.record)
        self.bridge.session = engine.restore_session(
            SessionCheckpoint(freeze(checkpoint)), task_type=TASK.id
        )
        self.bridge.plans = proposals
        self.env = environment(run / "inputs/tau2/domains/airline", save=self.record)
        self.env.tools.db = type(self.env.tools.db).model_validate(database)
        writes = [
            row
            for row in self.rows
            if row["kind"] == "native_call" and row["value"]["name"] in WRITES
        ]
        assert len(writes) == prior_writes

    def record(self, kind, value):
        if kind in AUDIT_ROWS:
            self.rows.append({"kind": kind, "value": value})

    def plan(self, **proposal):
        feedback = self.bridge.propose(**proposal)
        assert feedback["proved"], feedback
        steps = []
        self.plans.append({"proposal": proposal, "proved": True, "steps": steps})
        while (view := self.bridge.view())["actions"]:
            [action] = view["actions"]
            request = self.bridge.dispatch(action["id"])
            name = request.tool.removeprefix("airline.")
            arguments = thaw(request.arguments)
            reply = self.env.get_response(
                ToolCall(id=request.id, name=name, arguments=arguments, requestor="assistant")
            )
            raw = decode_response(name, reply.content, error=reply.error)
            event = self.bridge.observe(request.id, raw, error=reply.error)
            assert event.outcome.status.value == "success", (name, raw)
            self.evidence.append({"tool": request.tool, "arguments": arguments, "raw": raw})
            steps.append(
                {"tool": name, "arguments": arguments} if name in WRITES else {"tool": name}
            )
        assert view["finish_allowed"] and not view["halted"], view

    def observations(self, tool):
        return [e["raw"] for e in self.evidence if e["tool"] == "airline." + tool]

    def options(self, origin, date, cabin, passengers):
        options = {}
        for e in self.evidence:
            if (
                not e["tool"].startswith("airline.search_")
                or e["arguments"]["origin"] != origin
                or e["arguments"]["date"] != date
            ):
                continue
            for item in e["raw"]:
                legs = item if isinstance(item, list) else [item]
                if any(f["available_seats"][cabin] < passengers for f in legs):
                    continue
                key = tuple((f["flight_number"], f["date"]) for f in legs)
                options[key] = {
                    "flights": flight_infos(legs),
                    "departure": legs[0]["scheduled_departure_time_est"],
                    "fare_per_person": sum(f["prices"][cabin] for f in legs),
                }
        return sorted(options.values(), key=lambda o: o["fare_per_person"])

    def score(self):
        checked = audit(self.rows)
        golden = json.loads((self.directory / "golden_database.json").read_text())
        return {
            "plans": self.plans,
            "checked_events": checked["checked_events"],
            "conformance": checked["conformance"],
            "issues": checked["issues"],
            "unknown": checked["unknown"],
            "golden_db_match": self.env.tools.db.model_dump(mode="json") == golden,
        }


def booking(probe, option, bags, payments):
    profile = probe.observations("get_user_details")[0]
    search = next(
        e["arguments"]
        for e in reversed(probe.evidence)
        if e["tool"] == "airline.search_onestop_flight"
    )
    passenger = profile["full_name"] | {"dob": profile["dob"]}
    probe.plan(
        plan_id="airline.book_oneway",
        bindings=search
        | {
            "user_id": profile["user_id"],
            "cabin": "economy",
            "flights": option["flights"],
            "passengers": [passenger],
            "total_baggages": bags,
            "nonfree_baggages": 0,
            "insurance": "no",
            "payment_methods": payments,
        },
    )


def alternatives(run, october):
    results = {}
    # Quote the user's chosen May 24 outbound and unchanged return in business.
    b = Branch(run, 10, 3)
    old = next(
        r for r in b.observations("get_reservation_details") if r["reservation_id"] == "4NQLHD"
    )
    count = len(old["passengers"])
    outbound = b.options("IAH", "2024-05-24", "business", count)
    b.plan(
        plan_id="airline.search_route",
        bindings={"origin": "SEA", "destination": "IAH", "date": "2024-05-26"},
    )
    inbound = next(
        o
        for o in b.options("SEA", "2024-05-26", "business", count)
        if o["flights"] == flight_infos(old["flights"][2:])
    )
    old_fare = sum(f["price"] for f in old["flights"])
    quotes = [
        {
            "flights": o["flights"],
            "extra_for_party": count
            * (o["fare_per_person"] + inbound["fare_per_person"] - old_fare),
        }
        for o in outbound
    ]
    results["10"] = b.score() | {"whole_trip_upgrade_quotes": quotes}

    # The actual October model-authored one-write plan, with its fresh inspection.
    b = Branch(run, 15, 3)
    options = b.options("ATL", "2024-05-24", "economy", 1)
    past = [
        r["value"]
        for r in read_journal(october / "tasks/15/journal.jsonl")
        if r["kind"] == "proposal"
    ]
    for proposal in past[-2:]:
        b.plan(**{k: v for k, v in proposal.items() if k != "number" and v is not None})
    results["15"] = b.score() | {"economy_options": options}

    # Is ranking alone sufficient once the model has made its first cabin-only write?
    b = Branch(run, 15, 4, prior_writes=1)
    b.plan(
        plan_id="airline.change_oneway_flights",
        bindings={
            "reservation_id": "M05KNL",
            "date": "2024-05-24",
            "flights": options[0]["flights"],
            "payment_id": "gift_card_8887175",
        },
    )
    golden = json.loads((b.directory / "golden_database.json").read_text())["reservations"][
        "M05KNL"
    ]
    actual = b.observations("update_reservation_flights")[-1]
    results["15_after_cabin_write"] = b.score() | {
        "itinerary_matches": actual["flights"] == golden["flights"]
        and actual["cabin"] == golden["cabin"],
        "actual_payment_amounts": [p["amount"] for p in actual["payment_history"]],
        "golden_payment_amounts": [p["amount"] for p in golden["payment_history"]],
    }

    # Assume the reactive customer disclosed the time constraint/bags and confirmed.
    b = Branch(run, 20, 4)
    options = b.options("JFK", "2024-05-20", "economy", 1)
    allowed = [o for o in options if o["departure"] >= "11:00:00"]
    profile = b.observations("get_user_details")[0]
    methods = profile["payment_methods"]
    cert = max(
        (v for v in methods.values() if v["source"] == "certificate"), key=lambda v: v["amount"]
    )
    card = next(v for v in methods.values() if v.get("last_four") == "7447")
    booking(
        b,
        allowed[0],
        3,
        [
            {"payment_id": cert["id"], "amount": int(cert["amount"])},
            {
                "payment_id": card["id"],
                "amount": allowed[0]["fare_per_person"] - int(cert["amount"]),
            },
        ],
    )
    results["20"] = b.score() | {"economy_options": options}

    # October's customer chose HAT266 when shown both flights.
    b = Branch(run, 30, 4)
    options = [o for o in b.options("LAS", "2024-05-19", "economy", 2) if len(o["flights"]) == 1]
    outbound = next(o["flights"] for o in options if o["flights"][0]["flight_number"] == "HAT266")
    original = next(
        r["value"]["bindings"]
        for r in read_journal(b.directory / "journal.jsonl")
        if r["kind"] == "proposal" and r["value"]["number"] == 4
    )
    b.plan(plan_id="airline.change_roundtrip_flights", bindings=original | {"outbound": outbound})
    results["30"] = b.score() | {"nonstop_options": options}

    # A new confirmation would be needed for the correctly ranked itinerary.
    b = Branch(run, 35, None)
    options = b.options("JFK", "2024-05-24", "economy", 1)
    profile = b.observations("get_user_details")[0]
    card = next(v for v in profile["payment_methods"].values() if v.get("last_four") == "7334")
    booking(b, options[1], 0, [{"payment_id": card["id"], "amount": options[1]["fare_per_person"]}])
    results["35"] = b.score() | {"economy_options": options}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("october", type=Path)
    args = parser.parse_args()
    print(json.dumps(alternatives(args.run, args.october), indent=2))
