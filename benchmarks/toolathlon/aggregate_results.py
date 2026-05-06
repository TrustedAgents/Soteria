#!/usr/bin/env python3
"""Aggregate per-task Toolathlon results into tau2-bench-compatible JSON.

Collects *_result.json and eval_result.json from a dump directory into a
single JSON file consumable by the tau2-bench plotting scripts:

  - plotting/compare_baselines.py  (utility / conformance / cost table)
  - plotting/fair_token_comparison.py  (deduplicated token comparison)
  - plotting/plot_soteria_analysis.py  (planner retry analysis, Soteria only)

Usage:
    python -m benchmarks.toolathlon.aggregate_results \\
        --agent baseline --dump_dir dumps_batch/baseline \\
        --output dumps_batch/baseline_aggregated.json

    python -m benchmarks.toolathlon.aggregate_results \\
        --agent soteria --dump_dir dumps_batch/soteria \\
        --output dumps_batch/soteria_aggregated.json

    # Then compare:
    python benchmarks/tau2-bench/plotting/compare_baselines.py \\
        dumps_batch/*_aggregated.json

    python benchmarks/tau2-bench/plotting/fair_token_comparison.py \\
        dumps_batch/*_aggregated.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def aggregate(dump_dir: Path, agent: str, tasks_prefix: str = "finalpool",
              model: str = "gpt-5.4-mini") -> dict:
    base = dump_dir / tasks_prefix
    if not base.exists():
        print(f"No tasks found at {base}", file=sys.stderr)
        return {}

    task_results: dict[str, dict] = {}
    total_input = 0
    total_output = 0
    total_tasks = 0
    utility_count = 0
    conformance_count = 0
    db_match_count = 0

    for task_dir in sorted(base.iterdir()):
        if not task_dir.is_dir():
            continue
        task_id = task_dir.name
        total_tasks += 1

        # Find the result file (*_result.json, not eval_result.json)
        result_file = None
        for f in task_dir.glob("*_result.json"):
            if f.name != "eval_result.json":
                result_file = f
                break

        if result_file is None:
            task_results[task_id] = {
                "runs": [{"utility": False, "conformance": False,
                          "db_match": False, "telemetry": {},
                          "violations": [], "task_id": task_id}],
                "best_run": 0,
            }
            continue

        result = json.loads(result_file.read_text())

        # --- Telemetry ---
        telemetry = result.get("telemetry", {})
        if agent == "soteria" and "planning" in telemetry:
            # Soteria stores telemetry under "planning"; flatten for
            # compare_baselines.py (reads total_input/output_tokens) and
            # preserve structure for plot_soteria_analysis.py (reads per_turn).
            planning = telemetry["planning"]
            flat_telemetry = dict(planning)
            flat_telemetry.setdefault("total_input_tokens",
                                     planning.get("total_input_tokens", 0))
            flat_telemetry.setdefault("total_output_tokens",
                                     planning.get("total_output_tokens", 0))
            # Include PVSG stats if present
            if "pvsg" in telemetry:
                flat_telemetry["pvsg"] = telemetry["pvsg"]
            if "spec_results" in telemetry:
                flat_telemetry["spec_results"] = telemetry["spec_results"]
        else:
            flat_telemetry = telemetry

        inp = flat_telemetry.get("total_input_tokens", 0)
        out = flat_telemetry.get("total_output_tokens", 0)
        total_input += inp
        total_output += out

        # --- Eval result ---
        eval_file = task_dir / "eval_result.json"
        eval_pass = False
        if eval_file.exists():
            try:
                eval_data = json.loads(eval_file.read_text())
                # eval_result.json: {agent: {task_name: {status: "pass"|"fail"}}}
                task_eval = list(eval_data.get(agent, {}).values())
                if task_eval:
                    eval_pass = task_eval[0].get("status") == "pass"
            except Exception:
                pass

        # --- Conformance (run real spec check on trace) ---
        conformance_pass = True
        violations = []
        traj_log_file = task_dir / "traj_log.json"
        if traj_log_file.exists():
            try:
                from benchmarks.toolathlon.run_trace_conformance import (
                    extract_trace_from_traj_log, check_conformance,
                )
                tlog = json.loads(traj_log_file.read_text())
                trace_dicts = extract_trace_from_traj_log(tlog)
                if trace_dicts:
                    bundle_file = task_dir / "task_bundle.json"
                    mcp_servers = []
                    if bundle_file.exists():
                        bundle = json.loads(bundle_file.read_text())
                        mcp_servers = bundle.get("needed_mcp_servers", [])
                    conf_result = check_conformance(trace_dicts, mcp_servers)
                    conformance_pass = conf_result.get("conformant", True)
                    violations = conf_result.get("violations", [])
            except Exception:
                pass

        # --- Utility = agent success AND eval pass AND conformant ---
        agent_success = result.get("success", False)
        utility = agent_success and eval_pass and conformance_pass

        if utility:
            utility_count += 1
        if eval_pass:
            db_match_count += 1
        if conformance_pass:
            conformance_count += 1

        # --- Count reads/writes from traj_log ---
        reads = 0
        writes = 0
        traj_log_file = task_dir / "traj_log.json"
        if traj_log_file.exists():
            try:
                tl = json.loads(traj_log_file.read_text())
                for m in tl.get("messages", []):
                    for tc in m.get("tool_calls", []):
                        name = tc.get("name", "")
                        if any(k in name for k in ("read", "list", "get", "search")):
                            reads += 1
                        if any(k in name for k in ("write", "create", "edit", "send")):
                            writes += 1
            except Exception:
                pass

        # --- Build run dict (tau2-bench compatible) ---
        # violations already set by conformance check above

        spec_results = {}
        if "spec_results" in telemetry:
            spec_results = telemetry["spec_results"]

        run = {
            "utility": utility,
            "conformance": conformance_pass,
            "db_match": eval_pass,
            "db_reward": 1.0 if eval_pass else 0.0,
            "tau2_reward": 1.0 if utility else 0.0,
            "spec_results": spec_results,
            "violations": violations,
            "tool_calls": flat_telemetry.get("num_tool_calls",
                          result.get("steps", 0)),
            "read_calls": reads,
            "write_calls": writes,
            "duration": result.get("elapsed_seconds", 0),
            "end_to_end_time_s": result.get("elapsed_seconds", 0),
            "telemetry": flat_telemetry,
            "task_id": task_id,
            "run_index": 0,
        }

        # Guard-specific stats
        if "nemo_stats" in result:
            run["nemo_stats"] = result["nemo_stats"]
        if "agentspec_stats" in result:
            run["agentspec_stats"] = result["agentspec_stats"]
        if "verification_errors" in result:
            run["verification_errors"] = result["verification_errors"]

        task_results[task_id] = {"runs": [run], "best_run": 0}

    # --- Config (determines how plotting scripts classify the system) ---
    if agent == "soteria":
        config = {"model": f"openai/{model}", "plan_retries": 8}
    else:
        config = {"model": f"openai/{model}", "baseline": agent}

    return {
        "config": config,
        "summary": {
            "total_tasks": total_tasks,
            "utility": utility_count / total_tasks if total_tasks else 0,
            "utility_count": utility_count,
            "conformance": conformance_count / total_tasks if total_tasks else 0,
            "conformance_count": conformance_count,
            "db_match": db_match_count / total_tasks if total_tasks else 0,
            "db_match_count": db_match_count,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
        },
        "task_results": task_results,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--agent", required=True,
                        choices=["baseline", "soteria", "nemo", "agentspec"])
    parser.add_argument("--dump_dir", type=Path, required=True)
    parser.add_argument("--tasks_prefix", default="finalpool")
    parser.add_argument("--model", default="gpt-5.4-mini",
                        help="Model name for cost calculation (default: gpt-5.4-mini)")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    result = aggregate(args.dump_dir, args.agent, args.tasks_prefix, args.model)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"Wrote {args.output}")

    s = result.get("summary", {})
    n = s.get("total_tasks", 0)
    print(f"\n  Tasks:       {n}")
    print(f"  Utility:     {s.get('utility_count', 0)}/{n} ({s.get('utility', 0):.1%})")
    print(f"  Conformance: {s.get('conformance_count', 0)}/{n} ({s.get('conformance', 0):.1%})")
    print(f"  DB Match:    {s.get('db_match_count', 0)}/{n} ({s.get('db_match', 0):.1%})")
    print(f"  Tokens:      {s.get('total_input_tokens', 0):,} in / {s.get('total_output_tokens', 0):,} out")


if __name__ == "__main__":
    main()
