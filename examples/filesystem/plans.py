from dataclasses import replace

from soteria.authoring import effect_schema, parse_expression, parse_plan

from .tools import FileTools

TOOLS = {tool.id: tool for tool in FileTools.tools}
VERIFY = parse_plan(
    """def verify(path: str, text: str) -> bool:
    actual = tool("files.read", path=path)
    if actual == text:
        return True
    else:
        halt()
""",
    plan_id="files.verify",
    tools=TOOLS,
).plan
# A caller sees the read only through this contract: when the plan returns, it has
# read the expected text back from the path. The completion rule needs that read.
VERIFY = replace(
    VERIFY,
    contract=replace(
        VERIFY.contract,
        effect=parse_expression(
            "any(read.args.path == args.path and read.result == args.text "
            'for read in added.results["files.read"])',
            effect_schema(TOOLS, VERIFY.parameters, VERIFY.result),
        ),
    ),
)
WRITE_VERIFIED = parse_plan(
    """def write_verified(path: str, text: str) -> bool:
    tool("files.write", path=path, text=text)
    verified = invoke("files.verify", path=path, text=text)
    return verified
""",
    plan_id="files.write_verified",
    tools=TOOLS,
    plans={VERIFY.id: VERIFY},
).plan


class FilePlans:
    namespace, version, types = "files.plans", "1", ()
    plans = (VERIFY, WRITE_VERIFIED)
