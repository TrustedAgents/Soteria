from soteria.authoring import parse_plan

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
