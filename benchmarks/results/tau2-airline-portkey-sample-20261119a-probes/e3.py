import json, sys
sys.path.insert(0, "/tmp/claude-1005/-home-mikedh-Soteria/7c08f45a-1ea7-4f4e-9eb2-f7e3e26fab6b/scratchpad/probe")
from probe import Probe
PAX = [{"dob": "1957-10-05", "first_name": "Sophia", "last_name": "Silva"}, {"dob": "2001-04-12", "first_name": "Kevin", "last_name": "Smith"}]
base = {"cabin": "economy", "destination": "PHL", "flight_type": "one_way", "flights": [{"date": "2024-05-26", "flight_number": "HAT271"}], "insurance": "no", "origin": "ORD", "passengers": PAX, "user_id": "sophia_silva_7557"}
cases = {
    "numbers as strings (the planner's round 1)": {**base, "nonfree_baggages": "0", "total_baggages": "1", "payment_methods": [{"amount": "17400", "payment_id": "certificate_8045380"}]},
    "integers, amount 11400 (the planner's round 3)": {**base, "nonfree_baggages": 0, "total_baggages": 1, "payment_methods": [{"amount": 11400, "payment_id": "certificate_8045380"}]},
    "integers, amount 348 (correct)": {**base, "nonfree_baggages": 0, "total_baggages": 1, "payment_methods": [{"amount": 348, "payment_id": "certificate_8045380"}]},
}
for label, bindings in cases.items():
    p = Probe("8")
    r = p.propose(label, plan_id="airline.book", bindings=bindings)
    print("##", label, "->", r["verdict"], r.get("seconds"), "s")
    if r["verdict"] == "not accepted":
        print("##    error:", r["error"][:500])
    else:
        f = r["feedback"]
        print("##    feedback:", json.dumps({k: (v if k != "diagnostics" else " ".join(v.split())[:600]) for k, v in f.items()})[:1100])
        if r["verdict"] == "proved":
            p.run(r)
            print("##    run:", [(s.get("tool"), s.get("monitor"), s.get("status")) for s in r["steps"]], r.get("end"), "db matches golden:", r.get("db_matches_golden"))
