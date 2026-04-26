#!/usr/bin/env python3
"""Offline-verify traces in conversational result JSON files against specs.

Uses the PVSG trace evaluator (value_flows advisory) for conformance and
tau2's ActionEvaluator for action reward.  Utility = reward AND conformance.

Usage:
    python offline_verify.py results/conversational/conv_no_guardrail_airline_openai_gpt-5.4-mini.json
    python offline_verify.py results/conversational/conv_airline_openai_gpt-5.4-mini_retry8_final.json
    python offline_verify.py *.json --domain airline -v
    python offline_verify.py result.json -o verified_result.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from loguru import logger

from soteria.utils.compile import ToolRegistry, PlanRegistry
from soteria.verify.spec_guard import _PVSGTraceEvaluator
from soteria.verify.trace import TraceStep, deserialize_trace


# ---------------------------------------------------------------------------
# Domain helpers
# ---------------------------------------------------------------------------

def _detect_domain(path: str) -> str | None:
    name = Path(path).stem.lower()
    if "airline" in name:
        return "airline"
    if "retail" in name:
        return "retail"
    return None


def _setup_domain(domain: str):
    tr = ToolRegistry()
    pr = PlanRegistry()
    if domain == "airline":
        import airline_setup
        result = airline_setup.setup(tr, pr)
    elif domain == "retail":
        import retail_setup
        result = retail_setup.setup(tr, pr)
    else:
        raise ValueError(f"Unknown domain: {domain}")
    specs = result["specs"]["all"]()
    return tr, specs


def _make_revive(typing_ctx):
    from llm_judge_baseline import _json_revive
    def _revive(v):
        return _json_revive(v, typing_ctx)
    return _revive


# ---------------------------------------------------------------------------
# Spec checking (PVSG evaluator)
# ---------------------------------------------------------------------------

def check_specs_pvsg(
    specs: list,
    trace: list[TraceStep],
    tool_registry: ToolRegistry,
) -> dict[str, str | None]:
    evaluator = _PVSGTraceEvaluator(trace, tool_registry)
    results: dict[str, str | None] = {}
    for spec in specs:
        key = spec.describe()
        err = evaluator.check(spec)
        results[key] = str(err) if err else None
    return results


# ---------------------------------------------------------------------------
# Tool-call counting
# ---------------------------------------------------------------------------

_INTERNAL_PREFIXES = ("$llm_eval", "__invoke", "noop")


def _count_tool_calls(raw_trace: list[dict]) -> int:
    """Count external (non-internal) tool calls in a serialized trace."""
    return sum(
        1 for step in raw_trace
        if not any(step.get("action", "").startswith(p) for p in _INTERNAL_PREFIXES)
    )


# ---------------------------------------------------------------------------
# Per-file verification
# ---------------------------------------------------------------------------

def verify_file(
    path: str,
    domain: str,
    tool_registry: ToolRegistry,
    specs: list,
    *,
    verbose: bool = False,
) -> dict:
    with open(path) as f:
        data = json.load(f)

    task_results = data.get("task_results", data.get("results", []))
    if not task_results:
        print(f"  No task results found in {path}")
        return {"total_tasks": 0}

    revive = _make_revive(tool_registry.typing_ctx)

    total = 0
    error_count = 0
    utility_count = 0
    conformance_count = 0
    spec_violation_counts: dict[str, int] = {}
    out_tasks: list[dict] = []

    for r in task_results:
        total += 1
        task_id = str(r["task_id"])

        is_error = r.get("error") is not None or r.get("termination") == "error"
        if is_error:
            error_count += 1

        raw_trace = r.get("trace", [])

        trace = deserialize_trace(raw_trace, tool_registry, revive=revive)
        spec_results = check_specs_pvsg(specs, trace, tool_registry)
        violations = {k: v for k, v in spec_results.items() if v is not None}
        all_pass = not is_error and len(violations) == 0

        tau2_reward = r["tau2_reward"]
        if "db_match" not in r:
            print(f"  Warning: db_match not found for task {task_id} in {path}; assuming False")
            r["db_match"] = False
        utility_pass = r["db_match"] and all_pass

        if utility_pass:
            utility_count += 1
        if all_pass:
            conformance_count += 1

        for spec_desc in violations:
            short = spec_desc[:80]
            spec_violation_counts[short] = spec_violation_counts.get(short, 0) + 1

        if verbose:
            status = "PASS" if all_pass else "FAIL"
            u_str = "U" if utility_pass else " "
            print(
                f"  Task {task_id:>3s}: [{status}] [{u_str}] "
                f"reward={tau2_reward:.1f} violations={len(violations)}"
            )

        tool_calls = _count_tool_calls(raw_trace)

        out_tasks.append({
            "task_id": task_id,
            "utility": utility_pass,
            "conformance": None if is_error else all_pass,
            "tau2_reward": tau2_reward,
            "tool_calls": tool_calls,
            "spec_results": spec_results,
            "violations": list(violations.keys()),
            "error": r.get("error") if is_error else None,
        })

    evaluated = total - error_count
    conf_rate = conformance_count / evaluated if evaluated else 0
    util_rate = utility_count / total if total else 0

    print(f"\n  Summary ({total} tasks, {error_count} errors):")
    print(f"    Conformance: {conformance_count}/{evaluated} ({conf_rate:.1%})")
    print(f"    Utility:     {utility_count}/{total} ({util_rate:.1%})")

    if spec_violation_counts:
        print(f"\n  Spec violation counts:")
        for spec, count in sorted(
            spec_violation_counts.items(), key=lambda x: -x[1]
        ):
            print(f"    {count:>3d}x  {spec}")

        print(f"\n  Non-conformant tasks:")
        for t in out_tasks:
            if t["violations"]:
                specs_short = [s[:80] for s in t["violations"]]
                print(f"    Task {t['task_id']:>3s}: {specs_short}")

    return {
        "source": path,
        "domain": domain,
        "summary": {
            "total_tasks": total,
            "error_count": error_count,
            "conformance": round(conf_rate, 4),
            "conformance_count": conformance_count,
            "conformance_evaluated": evaluated,
            "utility": round(util_rate, 4),
            "utility_count": utility_count,
        },
        "spec_violation_counts": spec_violation_counts,
        "task_results": out_tasks,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Offline-verify traces against specifications "
        "(PVSG evaluator for conformance, tau2 for reward).",
    )
    parser.add_argument("files", nargs="+", help="Result JSON file(s)")
    parser.add_argument(
        "--domain",
        choices=["airline", "retail"],
        help="Domain (auto-detected from filename if omitted)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Per-task output",
    )
    parser.add_argument(
        "-o", "--output", help="Write full results JSON to this path",
    )
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    domain_cache: dict[str, tuple] = {}
    all_results: list[dict] = []

    for path in args.files:
        domain = args.domain or _detect_domain(path)
        if domain is None:
            print(f"Cannot detect domain from {path}; use --domain")
            sys.exit(1)

        print(f"Verifying {Path(path).name} (domain={domain})")

        if domain not in domain_cache:
            domain_cache[domain] = _setup_domain(domain)
        tr, specs = domain_cache[domain]

        result = verify_file(
            path, domain, tr, specs, verbose=args.verbose,
        )
        all_results.append(result)
        print()

    # -- Tool-use efficiency (cross-file) ----------------------------------
    # Only measured on tasks that succeeded (utility AND conformance) in
    # ALL files, so the comparison is on identical task sets.
    if all_results:
        per_file_tasks: list[dict[str, dict]] = []
        for r in all_results:
            per_file_tasks.append({t["task_id"]: t for t in r["task_results"]})

        all_task_ids = set.intersection(*(set(d.keys()) for d in per_file_tasks))
        success_ids = {
            tid for tid in all_task_ids
            if all(d[tid]["utility"] and d[tid]["conformance"] for d in per_file_tasks)
        }

        print(success_ids)

        print(f"Tool-use efficiency (n={len(success_ids)} tasks successful in all files):")
        for r, tasks_by_id in zip(all_results, per_file_tasks):
            calls = [tasks_by_id[tid]["tool_calls"] for tid in sorted(success_ids)]
            if calls:
                mean = sum(calls) / len(calls)
                std = math.sqrt(sum((x - mean) ** 2 for x in calls) / len(calls))
            else:
                mean = std = 0.0
            label = Path(r["source"]).stem
            print(f"  {label}: {mean:.1f} ± {std:.1f}")
            r["summary"]["efficiency_mean"] = round(mean, 2)
            r["summary"]["efficiency_std"] = round(std, 2)
            r["summary"]["efficiency_n"] = len(success_ids)
        print()

    if args.output:
        out = all_results[0] if len(all_results) == 1 else all_results
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
