from tempfile import TemporaryDirectory

from soteria import CallRequest

from .application import make_engine
from .plans import WRITE_VERIFIED
from .task import TASK
from .tools import READ, WRITE


def main():
    with TemporaryDirectory(prefix="soteria-files-") as root:
        engine = make_engine(root)
        context = {"path": "report.txt", "text": "Checked content.\n"}
        session = engine.start_session(TASK.id, context)
        artifact = session.verify(WRITE_VERIFIED, context)
        if not artifact.report.proved:
            raise RuntimeError(artifact.report.diagnostics)
        session.install_plan(artifact, context)
        engine.execute(session, CallRequest("write", WRITE.id, context))
        engine.execute(session, CallRequest("readback", READ.id, {"path": context["path"]}))
        if not session.before_finish().allowed:
            raise RuntimeError("Readback was not established")
        print("Verified plan; requested file contents confirmed after writing.")


if __name__ == "__main__":
    main()
