from soteria import Policy, Specification, TaskType, trace_schema
from soteria.authoring import parse_expression

from .tools import CONTEXT, AirlineCatalog

SCHEMA = trace_schema({tool.id: tool for tool in AirlineCatalog.tools}, CONTEXT)


class CancellationPolicies:
    namespace, version, types = "tau.policies", "1", ()
    policies = (
        Policy(
            "tau.cancel_permission",
            "Cancel only the task user's eligible booking after presenting its details "
            "and obtaining confirmation, with no intervening cancellation invalidating either check.",
            (
                Specification(
                    "tau.cancel_permission.spec",
                    parse_expression(
                        "all(any(seen.index < call.index and seen.result.reservation_id == call.args.reservation_id "
                        "and seen.result.user_id == task.user_id and seen.result.eligible "
                        'and all(write.index <= seen.index or write.index >= call.index for write in attempts["tau.cancel"]) '
                        'for seen in results["tau.eligibility"]) '
                        "and any(reply.index < call.index and reply.result.reservation_id == call.args.reservation_id "
                        "and reply.result.confirmed "
                        'and all(write.index <= reply.index or write.index >= call.index for write in attempts["tau.cancel"]) '
                        'for reply in results["tau.confirm"]) for call in attempts["tau.cancel"])',
                        SCHEMA,
                    ),
                ),
            ),
        ),
    )


TASK = TaskType(
    "tau.cancellation_review",
    context=CONTEXT,
    required_policy_sets=(CancellationPolicies.namespace,),
    relevant_plans=("tau.review",),
)
