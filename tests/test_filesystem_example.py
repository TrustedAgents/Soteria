from test_dafny_plans import runner as base_runner

from examples.filesystem.application import make_engine
from examples.filesystem.plans import VERIFY, WRITE_VERIFIED
from examples.filesystem.task import TASK
from examples.filesystem.tools import READ, WRITE
from soteria import Alignment, CallRequest

CONTEXT = {"path": "report.txt", "text": "Full content.\n"}


def start(engine, plan=WRITE_VERIFIED):
    run = engine.start_session(TASK.id, CONTEXT)
    run.install_unverified_plan(plan, CONTEXT)
    return run


def test_write_needs_readback_and_later_write_requires_new_verification(tmp_path):
    engine = make_engine(tmp_path)
    run = start(engine)
    assert engine.execute(run, CallRequest("write", WRITE.id, CONTEXT)).dispatched
    assert not run.before_finish().allowed
    engine.execute(run, CallRequest("read", READ.id, {"path": CONTEXT["path"]}))
    assert run.before_finish().allowed
    engine.execute(run, CallRequest("rewrite", WRITE.id, CONTEXT, Alignment.OFF_PLAN))
    assert not run.before_finish().allowed
    # Plan replacement retains global history and requires another actual readback.
    run.install_unverified_plan(VERIFY, CONTEXT)
    engine.execute(run, CallRequest("reread", READ.id, {"path": CONTEXT["path"]}))
    assert run.before_finish().allowed


def test_equal_preexisting_contents_cannot_stand_in_for_required_write(tmp_path):
    (tmp_path / CONTEXT["path"]).write_text(CONTEXT["text"])
    engine = make_engine(tmp_path)
    run = start(engine, VERIFY)
    engine.execute(run, CallRequest("read", READ.id, {"path": CONTEXT["path"]}))
    assert run.before_finish().plan_accepted
    assert not run.before_finish().allowed


def test_scope_and_full_content_checks_prevent_wrong_writes(tmp_path):
    engine = make_engine(tmp_path)
    run = start(engine)
    for index, arguments in enumerate(
        ({**CONTEXT, "path": "other.txt"}, {**CONTEXT, "text": "partial"})
    ):
        assert not engine.execute(
            run, CallRequest(f"wrong-{index}", WRITE.id, arguments)
        ).dispatched
    assert not tuple(tmp_path.iterdir())


def test_mismatching_readback_halts_without_claiming_completion(tmp_path):
    engine = make_engine(tmp_path)
    run = start(engine)
    engine.execute(run, CallRequest("write", WRITE.id, CONTEXT))
    (tmp_path / CONTEXT["path"]).write_text("corrupted")
    engine.execute(run, CallRequest("read", READ.id, {"path": CONTEXT["path"]}))
    assert not run.before_finish().allowed


def test_real_dafny_and_checkpoint_replay_preserve_file_verification(tmp_path):
    engine = make_engine(tmp_path, dafny=base_runner.__wrapped__())
    run = engine.start_session(TASK.id, CONTEXT)
    artifact = run.verify(WRITE_VERIFIED, CONTEXT)
    assert artifact.report.proved, artifact.report.diagnostics
    run.install_plan(artifact, CONTEXT)
    engine.execute(run, CallRequest("write", WRITE.id, CONTEXT))
    engine.execute(run, CallRequest("read", READ.id, {"path": CONTEXT["path"]}))
    restored = engine.restore_session(run.checkpoint(), task_type=TASK.id)
    assert restored.before_finish().allowed
    assert (tmp_path / CONTEXT["path"]).read_text() == CONTEXT["text"]
