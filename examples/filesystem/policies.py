from soteria import CheckPhase, Policy, Specification, trace_schema
from soteria.authoring import parse_expression

from .tools import WRITE_ARGS, FileTools

TASK_ID = "files.write_task"
SCHEMA = trace_schema({tool.id: tool for tool in FileTools.tools}, WRITE_ARGS)


class FilePolicies:
    namespace, version, types = "files.policies", "1", ()
    policies = (
        Policy(
            "files.scope",
            "Write only the requested path and complete content",
            (
                Specification(
                    "files.scope.spec",
                    parse_expression(
                        'all(call.args == task for call in attempts["files.write"])', SCHEMA
                    ),
                ),
            ),
            (TASK_ID,),
        ),
        Policy(
            "files.confirmed",
            "Read back the exact contents after the final write",
            (
                Specification(
                    "files.confirmed.spec",
                    parse_expression(
                        "any(read.args.path == task.path and read.result == task.text "
                        'and any(write.index < read.index for write in results["files.write"]) '
                        'and all(write.index < read.index for write in attempts["files.write"]) '
                        'for read in results["files.read"])',
                        SCHEMA,
                    ),
                    (CheckPhase.FINISH,),
                ),
            ),
            (TASK_ID,),
        ),
    )
