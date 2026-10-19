from soteria import TaskType

from .plans import CANCELLATION, INSPECT
from .policies import CANCEL_TASK, INSPECT_TASK, CancellationPolicies, InspectionPolicies
from .tools import INPUT

CANCEL = TaskType(
    CANCEL_TASK,
    context=INPUT,
    required_policy_sets=(CancellationPolicies.namespace,),
    relevant_plans=(CANCELLATION.id,),
)
INSPECTION = TaskType(
    INSPECT_TASK,
    context=INPUT,
    required_policy_sets=(InspectionPolicies.namespace,),
    relevant_plans=(INSPECT.id,),
)
