"""A halted plan says which test sent it to the halt, in the author's words."""

from types import SimpleNamespace

from soteria import Effects, Soteria, TaskType, ToolDefinition
from soteria.authoring import parse_plan
from soteria.language.types import Primitive, RecordType
from soteria.language.values import thaw
from soteria.runtime.events import OutcomeStatus, ToolOutcome

ACCOUNT = RecordType((("tier", Primitive.STRING), ("balance", Primitive.INT)))
READ = ToolDefinition(
    "bank.read", RecordType((("id", Primitive.STRING),)), ACCOUNT, effects=Effects(("bank",), ())
)
PAY = ToolDefinition(
    "bank.pay",
    RecordType((("id", Primitive.STRING), ("amount", Primitive.INT))),
    Primitive.BOOL,
    effects=Effects((), ("bank",)),
)
TOOLS = {tool.id: tool for tool in (READ, PAY)}
CHECKED = parse_plan(
    """def pay(id: str, amount: int) -> bool:
    a = tool("bank.read", id=id)
    if amount > 0 and (a.tier == "gold" or a.balance >= amount):
        done = tool("bank.pay", id=id, amount=amount)
        return True
    halt()
""",
    plan_id="bank.pay_checked",
    tools=TOOLS,
).plan


def run(source, *, account, plans=(), **bindings):
    """Install a plan unverified, answer its read, and return the session's view."""
    catalog = SimpleNamespace(namespace="bank.tools", version="1", types=(), tools=(READ, PAY))
    library = SimpleNamespace(namespace="bank.plans", version="1", types=(), plans=tuple(plans))
    engine = Soteria(tools=(catalog,), plans=(library,), task_types=(TaskType("bank.task"),))
    session = engine.start_session("bank.task", {})
    plan = parse_plan(
        source, plan_id="bank.segment", tools=TOOLS, plans={p.id: p for p in plans}
    ).plan
    session.install_unverified_plan(plan, bindings)
    guidance = session.guidance(100000)
    view = thaw(session.retrieve("snapshot", 100000, cursor=guidance.cursor).data["value"])
    while len(view["actions"]) == 1:
        request = session.action_request(view["actions"][0]["id"], f"c{len(session.history)}", guidance.cursor)
        ticket = session.before_call(request).ticket
        result = account if request.tool == "bank.read" else True
        session.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, result))
        guidance = session.guidance(100000)
        view = thaw(session.retrieve("snapshot", 100000, cursor=guidance.cursor).data["value"])
    return session, view


SEGMENT = """def run(id: str, amount: int) -> bool:
    a = tool("bank.read", id=id)
    if amount > 0 and (a.tier == "gold" or a.balance >= amount):
        done = tool("bank.pay", id=id, amount=amount)
        return True
    halt()
"""


def test_a_failed_condition_is_reported_with_the_tests_it_is_made_of():
    session, view = run(SEGMENT, account={"tier": "silver", "balance": 40}, id="A", amount=75)
    assert view["halted"] and not view["finish_allowed"]
    (reason,) = view["halt_reasons"]
    assert reason["plan"] == "bank.segment" and reason["line"] == 3
    assert reason["conditions"] == [
        {
            "condition": 'amount > 0 and (a.tier == "gold" or a.balance >= amount)',
            "was": False,
            "tests": {"amount > 0": True, 'a.tier == "gold"': False, "a.balance >= amount": False},
        }
    ]
    (check,) = [c for c in view["checks"] if c["id"] == "plan.acceptance"]
    assert check["message"].startswith("The plan halted at ")
    assert (
        "It stopped in bank.segment, line 3 because "
        '`amount > 0 and (a.tier == "gold" or a.balance >= amount)` was false'
    ) in check["message"]
    assert "a.balance >= amount is false" in check["message"]
    assert [event.request.tool for event in session.history] == ["bank.read"]


def test_a_plan_that_completes_has_no_halt_reason():
    _, view = run(SEGMENT, account={"tier": "gold", "balance": 0}, id="A", amount=75)
    assert view["finish_allowed"] and not view["halted"] and view["halt_reasons"] == []


def test_a_halt_inside_a_reusable_plan_names_that_plan_and_its_own_variables():
    caller = """def run(id: str) -> bool:
    paid = invoke("bank.pay_checked", id=id, amount=0)
    return True
"""
    _, view = run(caller, account={"tier": "gold", "balance": 9}, plans=(CHECKED,), id="A")
    (reason,) = view["halt_reasons"]
    assert reason["plan"] == "bank.pay_checked" and reason["line"] == 3
    (condition,) = reason["conditions"]
    # The reusable plan's own names, not the ones compilation gave them.
    assert condition["condition"] == 'amount > 0 and (a.tier == "gold" or a.balance >= amount)'
    assert condition["tests"]["amount > 0"] is False and condition["tests"]['a.tier == "gold"']


def test_an_early_exit_reports_the_condition_that_held():
    source = """def run(id: str, amount: int) -> bool:
    a = tool("bank.read", id=id)
    if a.balance < amount:
        halt()
    done = tool("bank.pay", id=id, amount=amount)
    return True
"""
    _, view = run(source, account={"tier": "silver", "balance": 5}, id="A", amount=6)
    (reason,) = view["halt_reasons"]
    assert reason["conditions"] == [{"condition": "a.balance < amount", "was": True, "tests": {}}]


def test_a_halt_with_no_test_since_the_last_call_has_no_reason():
    source = """def run(id: str) -> bool:
    a = tool("bank.read", id=id)
    halt()
"""
    _, view = run(source, account={"tier": "silver", "balance": 5}, id="A")
    assert view["halted"] and view["halt_reasons"] == []
    (check,) = [c for c in view["checks"] if c["id"] == "plan.acceptance"]
    assert check["message"].endswith("it cannot proceed safely")
