from soteria import Primitive, RecordType, SequenceType
from soteria.authoring import DecisionSpec, PlanContract, parse_expression, parse_plan

from .tools import CONTEXT, FACTS, AirlineCatalog

TOOLS = {tool.id: tool for tool in AirlineCatalog.tools}
CHOICE_INPUT = RecordType(
    (
        ("user_id", Primitive.STRING),
        ("brief", Primitive.STRING),
        ("current", FACTS),
        ("bookings", SequenceType(FACTS)),
    )
)
CHOICE = DecisionSpec(
    "tau.choose_cancellation",
    CHOICE_INPUT,
    Primitive.BOOL,
    description="Does this user's request call for cancelling the current reservation? "
    "Compare all bookings where needed. Return true only for the requested change; "
    "eligibility and confirmation are checked separately before cancellation.",
)
READ = parse_plan(
    """def read(reservation_id: str) -> Facts:
    facts = tool("tau.inspect", reservation_id=reservation_id)
    return facts
""",
    plan_id="tau.read",
    tools=TOOLS,
    types={"Facts": FACTS},
).plan
PROCESS = parse_plan(
    """def process(user_id: str, brief: str, current: Facts, bookings: list[Facts]) -> bool:
    selected = decide("tau.choose_cancellation", user_id=user_id, brief=brief, current=current, bookings=bookings)
    if selected:
        eligibility = tool("tau.eligibility", reservation_id=current.reservation_id)
        if eligibility.eligible and eligibility.user_id == user_id:
            confirmation = tool("tau.confirm", reservation_id=current.reservation_id)
            if confirmation.confirmed:
                result = tool("tau.cancel", reservation_id=current.reservation_id)
                return result
            else:
                return False
        else:
            return False
    else:
        return False
""",
    plan_id="tau.process",
    tools=TOOLS,
    types={"Facts": FACTS},
    decisions={CHOICE.id: CHOICE},
).plan
ROOT = parse_plan(
    """def review(user_id: str, brief: str) -> list[Facts]:
    profile = tool("tau.profile", user_id=user_id)
    bookings = foreach("tau.read", profile.reservations, args={"reservation_id": item}, max_items=7)
    return bookings
""",
    plan_id="tau.review",
    tools=TOOLS,
    plans={READ.id: READ},
    types={"Facts": FACTS},
    contract=PlanContract(requires=parse_expression("args.user_id != ''", {"args": CONTEXT})),
).plan


class CancellationPlans:
    namespace, version, types = "tau.plans", "1", ()
    plans = (READ, PROCESS, ROOT)
