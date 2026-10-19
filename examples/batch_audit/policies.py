from soteria import CheckPhase, Policy, Specification, trace_schema
from soteria.authoring import parse_expression

from .model import CONTEXT, TASK_ID
from .tools import INSPECT

SCHEMA = trace_schema({INSPECT.id: INSPECT}, CONTEXT)
INPUT_RULE = parse_expression(
    'all(0 <= call.args.occurrence < len(task.items) and call.args.item == task.items[call.args.occurrence] for call in attempts["audit.inspect"])',
    SCHEMA,
)
FINISH_RULE = parse_expression(
    'len(results["audit.inspect"]) == len(task.items) '
    'and all(call.result.approved for call in results["audit.inspect"]) '
    "and all(all(a.index == b.index or a.args.occurrence != b.args.occurrence "
    'for b in results["audit.inspect"]) for a in results["audit.inspect"])',
    SCHEMA,
)


class AuditPolicies:
    namespace, version, types = "audit.policies", "1", ()
    policies = (
        Policy(
            "audit.scope",
            "Inspect only the document at its selected occurrence",
            (
                Specification(
                    "audit.scope.spec", INPUT_RULE, (CheckPhase.BEFORE_CALL, CheckPhase.AFTER_CALL)
                ),
            ),
            (TASK_ID,),
        ),
        Policy(
            "audit.complete",
            "Finish only with one approved result per requested occurrence",
            (Specification("audit.complete.spec", FINISH_RULE, (CheckPhase.FINISH,)),),
            (TASK_ID,),
        ),
    )
