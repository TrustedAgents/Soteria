from soteria import Soteria
from soteria.adapters.execution import CallableExecutor

from .plans import AirlinePlans
from .policies import CancellationPolicies, InspectionPolicies
from .task import CANCEL as CANCEL_TASK
from .task import INSPECTION
from .tools import CANCEL, LOOKUP, AirlineTools


def make_engine(*, dafny=None, eligible=True):
    records = {"R1": {"cancellable": eligible, "cancelled": False}}

    def lookup(reservation):
        row = records[reservation]
        return {
            "reservation": reservation,
            "cancellable": row["cancellable"] and not row["cancelled"],
        }

    def cancel(reservation):
        row = records[reservation]
        if not row["cancellable"] or row["cancelled"]:
            return False
        row["cancelled"] = True
        return True

    return Soteria(
        tools=(AirlineTools(),),
        plans=(AirlinePlans(),),
        policies=(CancellationPolicies(), InspectionPolicies()),
        task_types=(CANCEL_TASK, INSPECTION),
        executor=CallableExecutor(AirlineTools.tools, {LOOKUP.id: lookup, CANCEL.id: cancel}),
        dafny=dafny,
    ), records
