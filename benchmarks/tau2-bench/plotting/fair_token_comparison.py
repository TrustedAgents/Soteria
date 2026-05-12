#!/usr/bin/env python3
"""Fair token comparison across Soteria and baselines.

The raw telemetry sums API-reported prompt_tokens across all planner
retries.  Since each retry re-sends the full prompt (system prompt +
plan syntax + tool defs + policy), the raw sum triple-counts the shared
prefix.  With server-side prompt caching (OpenAI, Anthropic), the
prefix is paid once and cached on subsequent retries.

This script computes **unique tokens** — the base prompt counted once
per turn, plus only the incremental new content per retry — for a fair
comparison against baselines where each LLM call is independent.

Usage:
    python fair_token_comparison.py results/conversational/airline-gpt-5.4-mini-pass-at-3/
    python fair_token_comparison.py path/to/soteria.json path/to/nemo.json path/to/no_guardrail.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _estimate_base_prompt_tokens(turn: dict, system_prompt_tokens: int) -> int:
    """Estimate the base prompt size (first attempt's input) for a turn.

    For 1-attempt turns, this equals planner_input_tokens.
    For multi-attempt turns, use first_compiled milestone if at attempt 1,
    otherwise estimate from total / attempts (slight overcount is fine
    since we're deduplicating the shared prefix).
    """
    attempts = turn.get("planner_attempts", 0)
    if attempts <= 1:
        return turn.get("planner_input_tokens", 0)

    ms = turn.get("plan_milestones", {})
    fc_attempt = ms.get("first_compiled_attempt", 0) or 0
    fc_in = ms.get("first_compiled_input_tokens", 0)

    if fc_attempt == 1 and fc_in > 0:
        return fc_in

    fv_attempt = ms.get("first_verified_attempt", 0) or 0
    fv_in = ms.get("first_verified_input_tokens", 0)
    if fv_attempt == 1 and fv_in > 0:
        return fv_in

    # Fallback: first attempt ≈ system_prompt + task overhead
    # The growth per retry is ~1-2K, so first attempt ≈ total/attempts
    # adjusted slightly downward
    total_in = turn.get("planner_input_tokens", 0)
    return total_in // attempts


def compute_soteria_fair(result_file: str, run_index: int = 0) -> dict:
    """Compute fair (deduplicated) token counts for a Soteria result."""
    with open(result_file) as f:
        data = json.load(f)

    raw_planner_in = 0
    raw_planner_out = 0
    raw_executor_in = 0
    raw_executor_out = 0
    fair_planner_in = 0
    total_attempts = 0
    total_turns = 0
    num_tasks = 0
    utility_count = 0
    conformance_count = 0
    db_match_count = 0

    for tid, td in data["task_results"].items():
        runs = td["runs"]
        r = runs[run_index] if run_index < len(runs) else runs[0]
        num_tasks += 1
        if r.get("utility"):
            utility_count += 1
        if r.get("conformance"):
            conformance_count += 1
        if r.get("db_match"):
            db_match_count += 1

        t = r.get("telemetry", {})
        sp = t.get("system_prompt_tokens", 0)

        for turn in t.get("per_turn", []):
            attempts = turn.get("planner_attempts", 0)
            pin = turn.get("planner_input_tokens", 0)
            pout = turn.get("planner_output_tokens", 0)
            ein = turn.get("executor_input_tokens", 0)
            eout = turn.get("executor_output_tokens", 0)

            raw_planner_in += pin
            raw_planner_out += pout
            raw_executor_in += ein
            raw_executor_out += eout
            total_attempts += attempts
            total_turns += 1

            if attempts <= 1:
                fair_planner_in += pin
            else:
                base = _estimate_base_prompt_tokens(turn, sp)
                incremental = pin - base * attempts
                # Fair = base (once) + incremental new content
                # incremental is total minus N copies of the base,
                # i.e. the sum of error feedback + prior responses
                # added across retries
                if incremental < 0:
                    incremental = 0
                fair_planner_in += base + incremental

    raw_total_in = raw_planner_in + raw_executor_in
    raw_total_out = raw_planner_out + raw_executor_out
    fair_total_in = fair_planner_in + raw_executor_in
    fair_total_out = raw_total_out  # output tokens are always unique

    return {
        "type": "soteria",
        "file": str(result_file),
        "config": data.get("config", {}),
        "num_tasks": num_tasks,
        "utility": utility_count,
        "conformance": conformance_count,
        "db_match": db_match_count,
        "total_turns": total_turns,
        "total_attempts": total_attempts,
        "raw": {
            "planner_in": raw_planner_in,
            "planner_out": raw_planner_out,
            "executor_in": raw_executor_in,
            "executor_out": raw_executor_out,
            "total_in": raw_total_in,
            "total_out": raw_total_out,
        },
        "fair": {
            "planner_in": fair_planner_in,
            "executor_in": raw_executor_in,
            "total_in": fair_total_in,
            "total_out": fair_total_out,
        },
        "savings": {
            "input_saved": raw_total_in - fair_total_in,
            "input_saved_pct": (raw_total_in - fair_total_in) / raw_total_in * 100
            if raw_total_in else 0,
        },
    }


def compute_baseline_fair(result_file: str, run_index: int = 0) -> dict:
    """Compute token counts for a baseline result (no dedup needed)."""
    with open(result_file) as f:
        data = json.load(f)

    config = data.get("config", {})
    baseline = config.get("baseline", "unknown")

    total_in = 0
    total_out = 0
    num_tasks = 0
    utility_count = 0
    conformance_count = 0
    db_match_count = 0

    task_results = data["task_results"]
    if isinstance(task_results, list):
        items = [(str(i), {"runs": [r]}) for i, r in enumerate(task_results)]
    else:
        items = task_results.items()

    for tid, td in items:
        if isinstance(td, dict) and "runs" in td:
            runs = td["runs"]
            r = runs[run_index] if run_index < len(runs) else runs[0]
        else:
            r = td
        num_tasks += 1
        if r.get("utility"):
            utility_count += 1
        if r.get("conformance"):
            conformance_count += 1
        if r.get("db_match"):
            db_match_count += 1

        t = r.get("telemetry", {})
        total_in += t.get("total_input_tokens", 0)
        total_out += t.get("total_output_tokens", 0)

    return {
        "type": baseline,
        "file": str(result_file),
        "config": config,
        "num_tasks": num_tasks,
        "utility": utility_count,
        "conformance": conformance_count,
        "db_match": db_match_count,
        "raw": {
            "total_in": total_in,
            "total_out": total_out,
        },
        "fair": {
            "total_in": total_in,
            "total_out": total_out,
        },
    }


def is_soteria_result(path: str) -> bool:
    with open(path) as f:
        data = json.load(f)
    config = data.get("config", {})
    return "plan_retries" in config or "baseline" not in config


def print_comparison(results: list[dict]) -> None:
    print()
    print(f"{'System':<25} {'Tasks':>5} {'Util':>6} {'Conf':>6} {'DB':>6} "
          f"{'Raw In':>12} {'Fair In':>12} {'Saved':>8} "
          f"{'Out':>10}")
    print("-" * 100)
    for r in results:
        n = r["num_tasks"]
        u = f"{r['utility']}/{n}"
        c = f"{r['conformance']}/{n}"
        d = f"{r['db_match']}/{n}"
        raw_in = r["raw"]["total_in"]
        fair_in = r["fair"]["total_in"]
        saved = raw_in - fair_in
        saved_s = f"-{saved/1000:.0f}K" if saved > 0 else "—"
        out = r["fair"]["total_out"]

        label = r["type"]
        cfg = r.get("config", {})
        if label == "soteria":
            retries = cfg.get("plan_retries", "?")
            label = f"Soteria (retry={retries})"
        elif label == "no_guardrail":
            label = "No Guardrail"
        elif label == "nemo_guardrail":
            label = "NeMo Guardrail"
        elif label == "llm_judge":
            label = "LLM Judge"
        elif label == "agentspec":
            label = "AgentSpec"

        print(f"{label:<25} {n:>5} {u:>6} {c:>6} {d:>6} "
              f"{raw_in:>12,} {fair_in:>12,} {saved_s:>8} "
              f"{out:>10,}")

    # Ratios vs smallest fair total
    baselines = [r for r in results if r["type"] != "soteria"]
    soteria = [r for r in results if r["type"] == "soteria"]
    if baselines and soteria:
        print()
        print("Ratios (Soteria / baseline):")
        for b in baselines:
            b_in = b["fair"]["total_in"]
            b_out = b["fair"]["total_out"]
            for s in soteria:
                s_in = s["fair"]["total_in"]
                s_out = s["fair"]["total_out"]
                retries = s.get("config", {}).get("plan_retries", "?")
                in_ratio = s_in / b_in if b_in else 0
                out_ratio = s_out / b_out if b_out else 0
                raw_ratio = s["raw"]["total_in"] / b_in if b_in else 0
                print(f"  Soteria(retry={retries}) vs {b['type']}: "
                      f"fair_in={in_ratio:.1f}x (raw={raw_ratio:.1f}x)  "
                      f"out={out_ratio:.1f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+",
                        help="Result JSON files or a directory containing them")
    parser.add_argument("--run", type=int, default=0,
                        help="Run index to use for pass@k results (default: 0)")
    args = parser.parse_args()

    files: list[str] = []
    for p in args.paths:
        path = Path(p)
        if path.is_dir():
            files.extend(str(f) for f in sorted(path.glob("*.json")))
        else:
            files.append(str(path))

    if not files:
        print("No JSON files found.", file=sys.stderr)
        return

    results = []
    for f in files:
        try:
            if is_soteria_result(f):
                results.append(compute_soteria_fair(f, args.run))
            else:
                results.append(compute_baseline_fair(f, args.run))
        except Exception as e:
            print(f"Warning: skipping {f}: {e}", file=sys.stderr)

    results.sort(key=lambda r: (r["type"] != "soteria", r["fair"]["total_in"]))
    print_comparison(results)


if __name__ == "__main__":
    main()
