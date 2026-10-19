from test_verified_admission import StubRunner

from benchmarks.guidance_payload import CASES, evaluate


def test_payload_comparison_counts_failed_tasks_repairs_and_retrievals_with_identical_traces():
    report = evaluate(sizes=(4096,), dafny=StubRunner())
    compact, full = (report["totals"][layout] for layout in ("compact", "full_context"))
    assert compact["attempts"] == full["attempts"] == len(CASES)
    assert compact["completed_conformant"] == full["completed_conformant"] == 3
    assert compact["input_payload_tokens"] < full["input_payload_tokens"]
    assert compact["output_payload_tokens"] == full["output_payload_tokens"]
    assert compact["exchanges"] == full["exchanges"] == 18
    for row in report["attempts"]:
        assert row["retrievals"] == 1 and row["tool_calls"] == 2
        assert row["input_payload_tokens"] > 0 and row["output_payload_tokens"] > 0
        if row["case"] == "blocked_then_recovered":
            assert row["blocks"] == 1
        if row["case"] == "disapproved":
            assert not row["completed_conformant"] and row["exchanges"] == 6
