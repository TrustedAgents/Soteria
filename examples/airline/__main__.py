from soteria import CallRequest

from .application import make_engine
from .plans import CANCELLATION
from .task import CANCEL as TASK
from .tools import CANCEL, LOOKUP


def main():
    engine, records = make_engine()
    context = {"reservation": "R1"}
    session = engine.start_session(TASK.id, context)
    artifact = session.verify(CANCELLATION, context)
    if not artifact.report.proved:
        raise RuntimeError(artifact.report.diagnostics)
    session.install_plan(artifact, context)
    for tool in (LOOKUP, CANCEL):
        engine.execute(session, CallRequest(tool.id, tool.id, context))
    if not session.before_finish().allowed:
        raise RuntimeError("Cancellation was not established")
    print(f"Verified cancellation; fixture state: {records}")


if __name__ == "__main__":
    main()
