import json
from types import SimpleNamespace as NS

import pytest

from benchmarks.airline.__main__ import run_paired
from soteria.telemetry import AttemptMetrics, ModelCallKind, ModelCallUsage, TokenUsage


def sources(tmp_path):
    for name in ("db.json", "tasks.json", "policy.md"):
        (tmp_path / name).write_text("fixture")
    return tmp_path


def test_pairs_alternate_order_and_preserve_failed_attempt_usage(tmp_path):
    order = []

    def attempt(case, data_dir, layout, factory, *, attempt_id, limits):
        order.append((case.id, layout))
        metrics = AttemptMetrics(
            attempt_id,
            case.id == "good",
            True,
            (ModelCallUsage(ModelCallKind.EXECUTION, TokenUsage(100, 20)),),
        )
        return metrics, {"id": attempt_id}

    output = tmp_path / "report.json"
    report = run_paired(
        (NS(id="good"), NS(id="bad")),
        sources(tmp_path),
        None,
        output=output,
        model="test-only",
        attempt=attempt,
    )
    assert order == [
        ("good", "compact"),
        ("good", "full_context"),
        ("bad", "full_context"),
        ("bad", "compact"),
    ]
    assert report["status"] == "complete" and report["active_attempt"] is None
    assert report["totals"]["compact"]["tokens_per_conformant_completion"] == 240
    assert len(json.loads(output.read_text())["attempts"]) == 4
    with pytest.raises(FileExistsError):
        run_paired((), tmp_path, None, output=output, model="test-only")


def test_interrupted_attempt_is_recorded_and_no_partial_efficiency_ratio_is_published(tmp_path):
    def attempt(*args, **kwargs):
        raise RuntimeError("Simulated harness failure")

    output = tmp_path / "partial.json"
    with pytest.raises(RuntimeError):
        run_paired(
            (NS(id="case"),),
            sources(tmp_path),
            None,
            output=output,
            model="test-only",
            attempt=attempt,
        )
    report = json.loads(output.read_text())
    assert report["status"] == "interrupted"
    assert report["active_attempt"] == "case:0:compact"
    assert report["totals"] is None and report["planned_attempts"] == 2
