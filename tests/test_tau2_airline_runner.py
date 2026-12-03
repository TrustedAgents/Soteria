import json
import os
from pathlib import Path

import pytest
from test_tau2_airline_native import Scripted

pytest.importorskip("tau2")
from tau2.utils import DATA_DIR

from benchmarks.tau2_airline.native import environment


@pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")
def test_full_orchestrator_and_evaluation_save_reproducible_attempt_without_live_models(
    tmp_path, monkeypatch
):
    from tau2.data_model.message import AssistantMessage
    from tau2.data_model.tasks import Task
    from tau2.registry import registry

    import benchmarks.tau2_airline.transport as transport_module
    from benchmarks.tau2_airline.run import run_task

    data = Path(DATA_DIR) / "tau2/domains/airline"
    if not (data / "db.json").exists():
        pytest.skip("Original tau2 airline data unavailable")
    (tmp_path / "inputs").symlink_to(Path(DATA_DIR), target_is_directory=True)
    try:
        registry.get_env_constructor("soteria_airline")
    except KeyError:
        registry.register_domain(
            lambda solo_mode=False: environment(data, solo_mode=solo_mode), "soteria_airline"
        )

    class FakeTransport(Scripted):
        def __init__(self, **kwargs):
            super().__init__()
            self.user_calls = 0

        def native_generate(self, **kwargs):
            responses = ["Please inspect reservation EHGLP3.", "###STOP###"]
            response = responses[self.user_calls]
            self.user_calls += 1
            return AssistantMessage(role="assistant", content=response)

        def metrics(self):
            return {"calls": self.calls + self.user_calls, "total_tokens": 0, "mock": True}

        def close(self):
            pass

    monkeypatch.setattr(transport_module, "OpenRouter", FakeTransport)
    task = Task.model_validate(json.loads((data / "tasks.json").read_text())[0])
    config = dict(
        model="mock",
        max_task_tokens=250000,
        max_output_tokens=4096,
        dafny_timeout_seconds=60,
        repair_limit=8,
        max_steps=100,
        max_errors=10,
        seed=42,
        task_timeout_seconds=3600,
    )
    result = run_task(tmp_path, config, task, "unused")
    assert result["status"] == "completed", result
    assert result["termination_reason"] == "user_stop"
    assert result["native_reward"] == 1
    assert result["evaluation"]["utility"] is True
    assert result["evaluation"]["conformance"] is True
    directory = tmp_path / "tasks" / task.id
    for name in (
        "task.json",
        "checkpoint.json",
        "trajectory.json",
        "simulation.json",
        "final_database.json",
        "golden_database.json",
        "usage.json",
        "result.json",
    ):
        assert (directory / name).is_file()
    assert result["usage"]["calls"] == 4
    backend = [
        json.loads(path.read_text()) for path in (tmp_path / "backend-proofs").glob("*.json")
    ]
    assert backend
    for proof in backend:
        assert proof["fingerprint"] and proof["source"] and proof["symbols"]
        assert proof["results"] and proof["settings"]["timeout_seconds"] > 0
    for path in (directory / "proofs").glob("*.json"):
        proof = json.loads(path.read_text())
        references = [s["certificate"] for s in proof["source_map"].get("summaries", ())]
        if admission := proof["source_map"].get("admission"):
            references.append(admission["certificate"])
        assert set(references) <= {p["fingerprint"] for p in backend if p["proved"]}


def test_suite_resume_skips_both_completed_and_interrupted_attempts(tmp_path, monkeypatch):
    from tau2.registry import registry

    import benchmarks.tau2_airline.run as runner
    from benchmarks.tau2_airline.recording import write_json

    data = Path(DATA_DIR) / "tau2/domains/airline"
    if not (data / "tasks.json").exists():
        pytest.skip("Original tau2 airline data unavailable")
    (tmp_path / "inputs").symlink_to(Path(DATA_DIR), target_is_directory=True)
    config = dict(
        task_ids=["0", "1", "2"],
        source_revision="test",
        dafny="unused",
        dotnet_root="unused",
        max_consecutive_errors=3,
    )
    write_json(tmp_path / "configuration.json", config)
    write_json(
        tmp_path / "manifest.json",
        {"files": {"configuration.json": runner.digest(tmp_path / "configuration.json")}},
    )
    write_json(tmp_path / "tasks/0/result.json", {"preserved": True})
    write_json(tmp_path / "tasks/1/started.json", {"preserved": True})
    monkeypatch.setattr(runner, "__file__", str(tmp_path / "source/benchmarks/tau2_airline/run.py"))
    monkeypatch.setattr(runner, "credentials", lambda *_: "unused")
    monkeypatch.setattr(registry, "register_domain", lambda *args: None)
    # execute sets process environment only; isolate that mutation from other tests.
    monkeypatch.setattr(runner.os, "environ", dict(os.environ))
    executed = []

    def fake_run(output, config, task, key):
        executed.append(task.id)
        result = dict(task_id=task.id, status="completed", provider_error=False)
        write_json(output / "tasks" / task.id / "result.json", result)
        return result

    monkeypatch.setattr(runner, "run_task", fake_run)
    runner.execute(tmp_path, tmp_path / "unused")
    runner.execute(tmp_path, tmp_path / "unused")
    assert executed == ["2"]
    assert json.loads((tmp_path / "tasks/0/result.json").read_text()) == {"preserved": True}
    assert json.loads((tmp_path / "tasks/1/started.json").read_text()) == {"preserved": True}
    assert (tmp_path / "tasks/1/interrupted.json").exists()
    (tmp_path / "configuration.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        runner.execute(tmp_path, tmp_path / "unused")
    assert executed == ["2"]


def test_database_snapshot_is_durable_and_a_later_unfinished_write_cannot_get_utility(tmp_path):
    from benchmarks.tau2_airline.evaluate import evaluate_attempt
    from benchmarks.tau2_airline.recording import Recorder, write_json

    save = Recorder(tmp_path)
    save("initial_database", {"some": "state"})
    write_json(tmp_path / "golden_database.json", {"some": "state"})
    assert evaluate_attempt(tmp_path)["utility"] is True
    save(
        "native_call",
        {"id": "unfinished", "name": "cancel_reservation", "arguments": {"reservation_id": "R"}},
    )
    assert evaluate_attempt(tmp_path)["utility"] is None
    save("database_after_write", {"after_call": "unfinished", "database": {"some": "partial"}})
    assert json.loads((tmp_path / "final_database.json").read_text()) == {"some": "partial"}
