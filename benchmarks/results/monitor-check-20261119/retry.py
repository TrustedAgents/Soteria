"""A rejected booking, then a NEW plan in the same session that reads again and retries."""
import json
from collections import Counter
from tau2.data_model.message import ToolCall
import monitor_check as M
from families import DAY, DESTINATION, ORIGIN, USERS, direct, plan, read_user, sample, search
from monitor_check import DATA, DB, Bridge, CallBlocked, PLANS, TOOL_MAP, WRITES, decode_response, environment, lit, parse_plan, shared_engine, sources, thaw

flight = direct(ORIGIN, DESTINATION, DAY)[0]
price = DB.flights[flight].dates[DAY].prices["economy"]
person = [{"first_name": "Pat", "last_name": "Test", "dob": "1990-01-01"}]

def run(bridge, env, source, execute):
    plan_ = parse_plan(source, plan_id=f"airline.case{bridge.plans}", tools=TOOL_MAP, plans=PLANS).plan
    bridge.plans += 1
    bridge.session.install_unverified_plan(plan_, {})
    for _ in range(20):
        view = bridge.view()
        if not view["actions"]:
            return "ended", None
        try:
            request = bridge.dispatch(view["actions"][0]["id"])
        except CallBlocked as error:
            return "blocked", [c["id"].removeprefix("tau2.").removesuffix(".spec") for c in error.checks]
        name = request.tool.removeprefix("airline.")
        if name in WRITES and not execute:
            return "allowed", None
        reply = env.get_response(ToolCall(id=request.id, name=name, arguments=thaw(request.arguments), requestor="assistant"))
        event = bridge.observe(request.id, decode_response(name, reply.content, error=reply.error), error=reply.error)
        if name in WRITES:
            return "executed:" + event.outcome.status.value, None

outcomes = Counter()
with_card = [u for u in USERS if "credit_card" in sources(u).values()]
for user in sample(with_card, 40):
    card = next(k for k, s in sources(user).items() if s == "credit_card")
    def book(amount):
        return (f'    b = tool("airline.book_reservation", user_id={lit(user.user_id)}, origin="{ORIGIN}", destination="{DESTINATION}", flight_type="one_way", cabin="economy", '
                f'flights={lit([{"flight_number": flight, "date": DAY}])}, passengers={lit(person)}, payment_methods={lit([{"payment_id": card, "amount": amount}])}, total_baggages=0, nonfree_baggages=0, insurance="no")\n')
    reads = read_user(user.user_id) + search(ORIGIN, DESTINATION, DAY)
    for label, second in (("retry on the old readings", plan(book(price))), ("retry after reading again", plan(reads, book(price)))):
        env = environment(DATA)
        bridge = Bridge(shared_engine(), lambda kind, value: None)
        first = run(bridge, env, plan(reads, book(price - 1)), execute=True)
        decision = run(bridge, env, second, execute=False)
        outcomes[(label, first[0], decision[0])] += 1
for key, count in sorted(outcomes.items()):
    print("##", key, count)
