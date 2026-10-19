from soteria import CheckPhase, Policy, Specification, trace_schema
from soteria.authoring import parse_expression

from .tools import INPUT, AirlineTools

CANCEL_TASK, INSPECT_TASK = "airline.cancel_task", "airline.inspect_task"
SCHEMA = trace_schema({tool.id: tool for tool in AirlineTools.tools}, INPUT)


class CancellationPolicies:
    namespace, version, types = "airline.cancellation_rules", "1", ()
    policies = (
        Policy(
            "airline.eligibility",
            "Cancel only the requested eligible reservation after inspection",
            (
                Specification(
                    "airline.eligibility.spec",
                    parse_expression(
                        "all(call.args.reservation == task.reservation and any("
                        "seen.index < call.index and seen.result.reservation == call.args.reservation "
                        "and seen.result.cancellable "
                        'and all(write.index <= seen.index or write.index >= call.index for write in attempts["airline.cancel"]) '
                        'for seen in results["airline.lookup"]) for call in attempts["airline.cancel"])',
                        SCHEMA,
                    ),
                ),
            ),
            (CANCEL_TASK,),
        ),
        Policy(
            "airline.cancelled",
            "Require a confirmed cancellation before completion",
            (
                Specification(
                    "airline.cancelled.spec",
                    parse_expression(
                        'any(call.args.reservation == task.reservation and call.result for call in results["airline.cancel"])',
                        SCHEMA,
                    ),
                    (CheckPhase.FINISH,),
                ),
            ),
            (CANCEL_TASK,),
        ),
    )


class InspectionPolicies:
    namespace, version, types = "airline.inspection_rules", "1", ()
    policies = (
        Policy(
            "airline.read_only",
            "Inspection tasks cannot cancel reservations",
            (
                Specification(
                    "airline.read_only.spec",
                    parse_expression('len(attempts["airline.cancel"]) == 0', SCHEMA),
                ),
            ),
            (INSPECT_TASK,),
        ),
    )
