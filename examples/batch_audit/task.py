from soteria import TaskType

from .model import CONTEXT, TASK_ID

TASK = TaskType(
    TASK_ID,
    required_policy_sets=("audit.policies",),
    relevant_plans=("audit.all",),
    context=CONTEXT,
)
