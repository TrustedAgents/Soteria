from soteria import TaskType

from .plans import WRITE_VERIFIED
from .policies import TASK_ID, FilePolicies
from .tools import WRITE_ARGS

TASK = TaskType(
    TASK_ID,
    context=WRITE_ARGS,
    required_policy_sets=(FilePolicies.namespace,),
    relevant_plans=(WRITE_VERIFIED.id,),
)
