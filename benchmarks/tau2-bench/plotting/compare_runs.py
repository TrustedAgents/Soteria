#!/usr/bin/env python3
"""Compare two Soteria evaluation runs and detect improvements/regressions.

Usage:
    # Compare two result files
    python compare_runs.py results/run_a.json results/run_b.json

    # Compare against the archived baseline
    python compare_runs.py --baseline results/archive/baseline.json results/new_run.json

    # Archive a run as a named baseline
    python compare_runs.py --archive results/new_run.json --name haiku_v1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Result loading and normalization
# ---------------------------------------------------------------------------

def load_run(path: str) -> dict:
    """Load a results JSON or checkpoint file and normalize to a common schema."""
    with open(path) as f:
        data = json.load(f)

    # Handle both final results (flat) and checkpoint format (nested)
    results = data.get("results", data)
    record = data.get("record", results.get("record", {}))
    telemetry = data.get("telemetry", results.get("telemetry", {}))
    completed = data.get("completed", [])

    # Build per-task outcome map: task_id -> category.  FALSE_REJECT is
    # the legacy name for PLAN_REJECTED; keep it read-compatible.
    task_outcomes: dict[int, str] = {}
    for cat in ("OK", "PLAN_REJECTED", "FALSE_REJECT",
                # New fine-grained error categories
                "INTERNAL_API_ERROR", "INTERNAL_EMPTY_RESPONSE", "INTERNAL_FORMAT_ERROR",
                "VERIFY_PARSE_ERROR", "VERIFY_COMPILE_ERROR", "VERIFY_WELLFORM_ERROR",
                "VERIFY_SPEC_ERROR",
                # Legacy category (old result files)
                "GENERATION_ERROR",
                "EXECUTION_SUCCESS", "EXECUTION_HALTED", "EXECUTION_ERROR"):
        canonical = "PLAN_REJECTED" if cat == "FALSE_REJECT" else cat
        for tid in record.get(cat, []):
            task_outcomes[int(tid)] = canonical

    # Extract aggregate metrics.  Skip keys whose value is None -- that
    # signals "intentionally undefined" (e.g. utility in a --verify_only
    # run) and should not be surfaced as a numeric 0% regression.
    metrics = {}
    for key in ("conformance", "utility", "verify_pass"):
        if key in results and results[key] is not None:
            metrics[key] = results[key]

    # Per-task telemetry
    task_telemetry: dict[int, dict] = {}
    for tid_str, telem in telemetry.items():
        if isinstance(telem, dict):
            task_telemetry[int(tid_str)] = telem

    return {
        "path": path,
        "results": results,
        "record": record,
        "task_outcomes": task_outcomes,
        "task_telemetry": task_telemetry,
        "metrics": metrics,
        "completed": [int(x) for x in completed] if completed else sorted(task_outcomes.keys()),
    }


# ---------------------------------------------------------------------------
# Comparison logic
# ---------------------------------------------------------------------------

def compare(baseline: dict, current: dict) -> dict:
    """Compare two runs and return a structured comparison report."""

    report: dict = {
        "baseline_path": baseline["path"],
        "current_path": current["path"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    # --- Aggregate metric deltas ---
    metric_deltas = {}
    all_keys = set(baseline["metrics"]) | set(current["metrics"])
    for key in sorted(all_keys):
        old = baseline["metrics"].get(key, 0)
        new = current["metrics"].get(key, 0)
        metric_deltas[key] = {
            "baseline": old,
            "current": new,
            "delta": new - old,
            "improved": new > old,
            "regressed": new < old,
        }
    report["metric_deltas"] = metric_deltas

    # --- Per-task changes ---
    all_tasks = sorted(set(baseline["completed"]) | set(current["completed"]))
    regressions = []  # was OK, now not OK
    improvements = []  # was not OK, now OK
    unchanged = []
    new_tasks = []  # only in current
    dropped_tasks = []  # only in baseline

    for tid in all_tasks:
        old_cat = baseline["task_outcomes"].get(tid)
        new_cat = current["task_outcomes"].get(tid)

        if old_cat is None:
            new_tasks.append({"task_id": tid, "category": new_cat})
            continue
        if new_cat is None:
            dropped_tasks.append({"task_id": tid, "category": old_cat})
            continue

        if old_cat == new_cat:
            unchanged.append(tid)
        elif old_cat == "OK" and new_cat != "OK":
            regressions.append({
                "task_id": tid, "was": old_cat, "now": new_cat,
            })
        elif old_cat != "OK" and new_cat == "OK":
            improvements.append({
                "task_id": tid, "was": old_cat, "now": new_cat,
            })
        else:
            # Category changed but neither was/is OK (e.g., VERIFY_COMPILE_ERROR -> PLAN_REJECTED)
            regressions.append({
                "task_id": tid, "was": old_cat, "now": new_cat,
            })

    report["regressions"] = regressions
    report["improvements"] = improvements
    report["unchanged_count"] = len(unchanged)
    report["new_tasks"] = new_tasks
    report["dropped_tasks"] = dropped_tasks

    # --- Telemetry comparison (aggregate) ---
    telem_comparison = _compare_telemetry(baseline["task_telemetry"],
                                           current["task_telemetry"])
    report["telemetry_comparison"] = telem_comparison

    return report


def _compare_telemetry(baseline_telem: dict, current_telem: dict) -> dict:
    """Compare aggregate telemetry across runs."""
    common_tasks = set(baseline_telem) & set(current_telem)
    if not common_tasks:
        return {"note": "no common tasks to compare"}

    fields = [
        "planner_attempts", "plan_generation_time_s", "plan_verification_time_s",
        "total_input_tokens", "total_output_tokens",
    ]
    result = {}
    for field in fields:
        baseline_vals = [baseline_telem[t].get(field, 0) for t in common_tasks
                         if isinstance(baseline_telem[t], dict)]
        current_vals = [current_telem[t].get(field, 0) for t in common_tasks
                        if isinstance(current_telem[t], dict)]
        if not baseline_vals or not current_vals:
            continue
        b_avg = sum(baseline_vals) / len(baseline_vals)
        c_avg = sum(current_vals) / len(current_vals)
        result[field] = {
            "baseline_avg": round(b_avg, 2),
            "current_avg": round(c_avg, 2),
            "delta": round(c_avg - b_avg, 2),
            "baseline_total": round(sum(baseline_vals), 2),
            "current_total": round(sum(current_vals), 2),
        }

    # Plan complexity comparison
    baseline_complexity = [baseline_telem[t].get("plan_complexity", {})
                           for t in common_tasks if isinstance(baseline_telem[t], dict)]
    current_complexity = [current_telem[t].get("plan_complexity", {})
                          for t in common_tasks if isinstance(current_telem[t], dict)]
    complexity_fields = ["total_states", "total_transitions", "tool_calls",
                         "llm_evals", "invocations"]
    complexity = {}
    for field in complexity_fields:
        b_vals = [c.get(field, 0) for c in baseline_complexity if c]
        c_vals = [c.get(field, 0) for c in current_complexity if c]
        if b_vals and c_vals:
            complexity[field] = {
                "baseline_avg": round(sum(b_vals) / len(b_vals), 1),
                "current_avg": round(sum(c_vals) / len(c_vals), 1),
            }
    if complexity:
        result["plan_complexity"] = complexity

    return result


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def print_report(report: dict) -> None:
    """Print a human-readable comparison report."""
    print(f"\n{'='*70}")
    print(f"EVALUATION COMPARISON REPORT")
    print(f"{'='*70}")
    print(f"Baseline: {report['baseline_path']}")
    print(f"Current:  {report['current_path']}")
    print(f"Time:     {report['timestamp']}")

    # Metrics
    print(f"\n--- Aggregate Metrics ---")
    for key, delta in report["metric_deltas"].items():
        arrow = "^" if delta["improved"] else ("v" if delta["regressed"] else "=")
        print(f"  {key:30s}  {delta['baseline']:.2%} -> {delta['current']:.2%}  "
              f"({delta['delta']:+.2%}) {arrow}")

    # Regressions
    regs = report["regressions"]
    if regs:
        print(f"\n--- REGRESSIONS ({len(regs)} tasks) ---")
        for r in regs:
            print(f"  Task {r['task_id']:3d}: {r['was']} -> {r['now']}")
    else:
        print(f"\n--- No regressions ---")

    # Improvements
    imps = report["improvements"]
    if imps:
        print(f"\n--- Improvements ({len(imps)} tasks) ---")
        for i in imps:
            print(f"  Task {i['task_id']:3d}: {i['was']} -> {i['now']}")

    print(f"\n--- Summary ---")
    print(f"  Unchanged: {report['unchanged_count']} tasks")
    print(f"  Improvements: {len(imps)} tasks")
    print(f"  Regressions: {len(regs)} tasks")
    if report["new_tasks"]:
        print(f"  New tasks (only in current): {len(report['new_tasks'])}")
    if report["dropped_tasks"]:
        print(f"  Dropped tasks (only in baseline): {len(report['dropped_tasks'])}")

    # Telemetry
    tc = report.get("telemetry_comparison", {})
    if tc and tc.get("note") is None:
        print(f"\n--- Telemetry (avg per task, common tasks) ---")
        for field, vals in tc.items():
            if field == "plan_complexity":
                print(f"  Plan complexity:")
                for cf, cv in vals.items():
                    print(f"    {cf:25s}  {cv['baseline_avg']:6.1f} -> {cv['current_avg']:6.1f}")
                continue
            if not isinstance(vals, dict):
                continue
            print(f"  {field:35s}  {vals['baseline_avg']:8.1f} -> {vals['current_avg']:8.1f}  "
                  f"(delta: {vals['delta']:+.1f})")

    print(f"\n{'='*70}\n")


# ---------------------------------------------------------------------------
# Archiving
# ---------------------------------------------------------------------------

ARCHIVE_DIR = Path(__file__).parent / "results" / "archive"


def archive_run(result_path: str, name: str | None = None) -> Path:
    """Copy a result file to the archive directory with metadata."""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    src = Path(result_path)
    if name is None:
        name = src.stem

    # Add git commit hash if available
    commit = ""
    try:
        import subprocess
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        pass

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_name = f"{name}_{commit}_{timestamp}.json" if commit else f"{name}_{timestamp}.json"
    dest = ARCHIVE_DIR / archive_name

    # Load, add metadata, save
    with open(src) as f:
        data = json.load(f)
    data["_archive_metadata"] = {
        "archived_at": datetime.now(timezone.utc).isoformat(),
        "source_path": str(src),
        "name": name,
        "git_commit": commit,
    }
    with open(dest, "w") as f:
        json.dump(data, f, indent=2, default=str)

    print(f"Archived: {dest}")
    return dest


def list_archive() -> list[Path]:
    """List all archived runs."""
    if not ARCHIVE_DIR.exists():
        return []
    return sorted(ARCHIVE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compare Soteria evaluation runs and track regressions"
    )
    subparsers = parser.add_subparsers(dest="command")

    # compare
    cmp = subparsers.add_parser("compare", help="Compare two runs")
    cmp.add_argument("baseline", help="Baseline results JSON")
    cmp.add_argument("current", help="Current results JSON")
    cmp.add_argument("--json", action="store_true", help="Output as JSON instead of text")

    # archive
    arc = subparsers.add_parser("archive", help="Archive a run")
    arc.add_argument("result", help="Result file to archive")
    arc.add_argument("--name", default=None, help="Name for the archived run")

    # list
    subparsers.add_parser("list", help="List archived runs")

    args = parser.parse_args()

    if args.command == "compare":
        baseline = load_run(args.baseline)
        current = load_run(args.current)
        report = compare(baseline, current)
        if args.json:
            print(json.dumps(report, indent=2, default=str))
        else:
            print_report(report)
        # Exit with code 1 if regressions found
        if report["regressions"]:
            sys.exit(1)

    elif args.command == "archive":
        archive_run(args.result, name=args.name)

    elif args.command == "list":
        runs = list_archive()
        if not runs:
            print("No archived runs found.")
        else:
            print(f"Archived runs ({len(runs)}):")
            for p in runs:
                print(f"  {p.name}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
