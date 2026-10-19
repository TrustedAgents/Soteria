from soteria.authoring import PlanContract, parse_expression, parse_plan

from .model import CONTEXT, ITEM
from .tools import INSPECT

ITEM_SOURCE = """def inspect(item: Item, occurrence: int) -> bool:
    report = tool("audit.inspect", item=item, occurrence=occurrence)
    if report.approved:
        return True
    else:
        halt()
"""
ITEM_PLAN = parse_plan(
    ITEM_SOURCE,
    plan_id="audit.one",
    tools={INSPECT.id: INSPECT},
    types={"Item": ITEM},
    filename="audit_one.py",
).plan

BATCH_SOURCE = """def inspect_all(items: list[Item]) -> list[bool]:
    approvals = foreach("audit.one", items, args={"item": item, "occurrence": index}, max_items=3)
    return approvals
"""
BATCH_PLAN = parse_plan(
    BATCH_SOURCE,
    plan_id="audit.all",
    tools={INSPECT.id: INSPECT},
    plans={ITEM_PLAN.id: ITEM_PLAN},
    types={"Item": ITEM},
    contract=PlanContract(requires=parse_expression("len(args.items) <= 3", {"args": CONTEXT})),
    filename="audit_all.py",
).plan


class AuditPlans:
    namespace, version, types = "audit.plans", "1", ()
    plans = (ITEM_PLAN, BATCH_PLAN)
