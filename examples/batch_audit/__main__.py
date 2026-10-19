from soteria import CallRequest

from .application import make_engine
from .plans import BATCH_PLAN
from .task import TASK
from .tools import INSPECT


def main():
    engine, inspections = make_engine()
    item = {"id": "doc-1", "text": "A document to inspect"}
    context = {"items": [item, item]}  # Equal values still have distinct occurrences.
    session = engine.start_session(TASK.id, context)
    artifact = session.verify(BATCH_PLAN, context)
    if not artifact.report.proved:
        raise RuntimeError(artifact.report.diagnostics)
    session.install_plan(artifact, context)
    for index, item in enumerate(context["items"]):
        engine.execute(
            session,
            CallRequest(f"inspect-{index}", INSPECT.id, {"item": item, "occurrence": index}),
        )
    restored = engine.restore_session(session.checkpoint(), task_type=TASK.id)
    print(
        f"Verified: {restored.proof_applicable}; completed: {restored.before_finish().allowed}; inspections: {inspections}"
    )


if __name__ == "__main__":
    main()
