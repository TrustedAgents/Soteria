from soteria import Soteria
from soteria.adapters.execution import CallableExecutor

from .plans import AuditPlans
from .policies import AuditPolicies
from .task import TASK
from .tools import INSPECT, AuditTools


def make_engine(*, dafny=None, details_size=1000, rejected=()):
    rejected = frozenset(rejected)
    inspections = []

    def inspect(item, occurrence):
        inspections.append((occurrence, item["id"]))
        return {
            "approved": occurrence not in rejected,
            "item_id": item["id"],
            "details": "e" * details_size,
        }

    engine = Soteria(
        tools=(AuditTools(),),
        plans=(AuditPlans(),),
        policies=(AuditPolicies(),),
        task_types=(TASK,),
        executor=CallableExecutor((INSPECT,), {INSPECT.id: inspect}),
        dafny=dafny,
    )
    return engine, inspections
