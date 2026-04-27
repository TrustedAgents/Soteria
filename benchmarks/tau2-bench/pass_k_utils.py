"""Shared utilities for pass@k evaluation across conversational runners."""
from __future__ import annotations

from typing import Any


def _run_sort_key(run: dict) -> tuple:
    """Sort key for best-run selection. Lower is better.

    Priority: utility > conformance > fewer tokens > fewer tool calls > faster.
    """
    conf = run.get("conformance")
    if conf is True:
        conf_rank = 0
    elif conf is False:
        conf_rank = 1
    else:
        conf_rank = 2

    t = run.get("telemetry") or {}
    tokens = (t.get("total_input_tokens", 0) or 0) + (t.get("total_output_tokens", 0) or 0)

    return (
        0 if run.get("utility") else 1,
        conf_rank,
        tokens,
        run.get("tool_calls", float("inf")),
        run.get("end_to_end_time_s") or float("inf"),
    )


def select_best_run(runs: list[dict]) -> int:
    """Return the index of the best run by priority ordering."""
    if not runs:
        return 0
    return min(range(len(runs)), key=lambda i: _run_sort_key(runs[i]))


def get_best_results(task_results: dict[str, dict]) -> list[dict]:
    """Extract the best run from each task, returning a flat list."""
    results = []
    for entry in task_results.values():
        runs = entry.get("runs", [])
        best = entry.get("best_run", 0)
        if runs:
            results.append(runs[min(best, len(runs) - 1)])
    return results


def pass_at_k_rate(task_results: dict[str, dict]) -> float:
    """Fraction of tasks where at least one run achieved utility=True."""
    if not task_results:
        return 0.0
    passed = sum(
        1 for entry in task_results.values()
        if any(r.get("utility", False) for r in entry.get("runs", []))
    )
    return passed / len(task_results)


def pass_at_k_db_match_rate(task_results: dict[str, dict]) -> float:
    """Fraction of tasks where at least one run achieved db_match=True.

    This is the success rate ignoring conformance (spec violations).
    """
    if not task_results:
        return 0.0
    passed = sum(
        1 for entry in task_results.values()
        if any(r.get("db_match", False) for r in entry.get("runs", []))
    )
    return passed / len(task_results)
