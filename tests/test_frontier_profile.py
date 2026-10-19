import pytest
from test_verified_admission import StubRunner

from benchmarks.frontier_profile import evaluate, fanout_plan


def test_grouping_and_merging_counts_preserve_single_actual_execution():
    report = evaluate(cases=((8, 1), (8, 4)), sizes=(256,), repeats=1, dafny=StubRunner())
    for case in report["cases"]:
        sample = case["samples"][0]
        assert sample["coverage"] == "exact" and sample["completed_conformant"]
        assert sample["distinct_actions"] == case["groups"]
        assert sample["selected_alternatives"] == 8 // case["groups"]
        assert sample["equivalent_configurations_merged"] == 8 // case["groups"] - 1
        assert sample["incompatible_pruned"] + sample["selected_alternatives"] == 8
        assert sample["actual_tool_calls"] == 1
        assert 0 < sample["tracking_ns"] <= sample["lifecycle_ns"]
        assert sample["peak_python_bytes"] >= sample["retained_python_bytes"] > 0
        assert sample["guidance_estimated_tokens"] <= 512


@pytest.mark.parametrize("frontiers,groups", [(0, 1), (4, 0), (3, 2), (True, 1)])
def test_invalid_fanout_does_not_change_the_expected_partition(frontiers, groups):
    with pytest.raises(ValueError):
        fanout_plan(frontiers, groups)
