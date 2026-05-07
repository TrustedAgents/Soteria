#!/usr/bin/env python3
"""Generate a comparison table of Soteria vs baselines.

Computes pass@1 utility, conformance, DB match, and per-task cost
for each result file.  For pass@k files, uses run_index=0 (first run).

Usage:
    python compare_baselines.py results/conversational/retail-gpt-5.4-mini/*.json
    python compare_baselines.py results/conversational/airline-gpt-5.4-mini-pass-at-3/*.json
    python compare_baselines.py dir1/ dir2/ --format latex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Cost per million tokens (USD)
# ---------------------------------------------------------------------------
COST_PER_MTOK: dict[str, dict[str, float]] = {
    "gpt-4o":          {"input": 2.50,  "output": 10.00},
    "gpt-4o-mini":     {"input": 0.15,  "output": 0.60},
    "gpt-5.4-mini":    {"input": 0.75,  "output": 4.50},
    "gpt-4.1-mini":    {"input": 0.40,  "output": 1.60},
    "gpt-4.1-nano":    {"input": 0.10,  "output": 0.40},
    "o4-mini":         {"input": 1.10,  "output": 4.40},
    "claude-sonnet-4": {"input": 3.00,  "output": 15.00},
    "gemini-3-flash":  {"input": 0.50,  "output": 3.00},
    "haiku-4.5":       {"input": 1.00,  "output": 5.00},
    "haiku-4-5":       {"input": 1.00,  "output": 5.00},
    "opus-4-6":        {"input": 5.00,  "output": 25.00},
}


def _get_cost_rates(model: str) -> dict[str, float]:
    m = model.lower()
    for key in COST_PER_MTOK:
        if key in m:
            return COST_PER_MTOK[key]
    raise ValueError(
        f"No pricing found for model '{model}'. "
        f"Add it to COST_PER_MTOK in compare_baselines.py. "
        f"Known models: {', '.join(COST_PER_MTOK.keys())}"
    )


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def _is_soteria(data: dict) -> bool:
    cfg = data.get("config", {})
    return "plan_retries" in cfg or "baseline" not in cfg


def _label(data: dict) -> str:
    cfg = data.get("config", {})
    if _is_soteria(data):
        retries = cfg.get("plan_retries", "?")
        return f"Soteria (retry={retries})"
    bl = cfg.get("baseline", "unknown")
    names = {
        "no_guardrail": "No Guardrail",
        "llm_judge": "LLM Judge",
        "nemo_guardrail": "NeMo Guardrail",
        "agentspec": "AgentSpec",
    }
    return names.get(bl, bl)


def extract_metrics(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)

    cfg = data.get("config", {})
    model = cfg.get("model", "default")
    rates = _get_cost_rates(model)
    in_rate = rates["input"] / 1e6
    out_rate = rates["output"] / 1e6

    task_results = data["task_results"]
    if isinstance(task_results, list):
        items = [(str(i), {"runs": [r]}) for i, r in enumerate(task_results)]
    else:
        items = list(task_results.items())

    n = 0
    utility = 0
    conformance = 0
    db_match = 0
    total_violations = 0
    total_reads = 0
    total_writes = 0
    total_tool_calls = 0
    total_cost = 0.0

    for tid, td in items:
        if isinstance(td, dict) and "runs" in td:
            r = td["runs"][0]
        else:
            r = td
        n += 1
        if r.get("utility"):
            utility += 1
        if r.get("conformance"):
            conformance += 1
        if r.get("db_match"):
            db_match += 1
        total_violations += len(r.get("violations", []))
        total_reads += r.get("read_calls", 0)
        total_writes += r.get("write_calls", 0)
        total_tool_calls += r.get("tool_calls", 0)

        t = r.get("telemetry", {})
        tok_in = t.get("total_input_tokens", 0)
        tok_out = t.get("total_output_tokens", 0)

        total_cost += tok_in * in_rate + tok_out * out_rate

    per_task_cost = total_cost / n if n else 0

    return {
        "file": str(path),
        "label": _label(data),
        "model": model,
        "num_tasks": n,
        "utility": utility,
        "conformance": conformance,
        "db_match": db_match,
        "total_violations": total_violations,
        "total_reads": total_reads,
        "total_writes": total_writes,
        "total_tool_calls": total_tool_calls,
        "total_cost": total_cost,
        "per_task_cost": per_task_cost,
    }


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def _util_reduction(r: dict) -> str:
    diff = r["db_match"] - r["utility"]
    n = r["num_tasks"]
    pct = diff / n * 100
    if diff == 0:
        return "0 (0.00%)"
    return f"-{diff} ({pct:.2f}%)"


def print_markdown(results: list[dict]) -> None:
    has_rw = any(r.get("total_reads", 0) or r.get("total_writes", 0) for r in results)
    if has_rw:
        print(f"\n| System | Utility | Conformance | DB Match | #Viol | Reads | Writes | Cost/task |")
        print(f"|--------|---------|-------------|----------|-------|-------|--------|-----------|")
    else:
        print(f"\n| System | Utility | Conformance | DB Match | Util. Reduction | #Viol | Cost/task |")
        print(f"|--------|---------|-------------|----------|-----------------|-------|-----------|")
    for r in results:
        u = f"{r['utility']}/{r['num_tasks']} ({r['utility']/r['num_tasks']:.2%})"
        c = f"{r['conformance']}/{r['num_tasks']} ({r['conformance']/r['num_tasks']:.2%})"
        d = f"{r['db_match']}/{r['num_tasks']} ({r['db_match']/r['num_tasks']:.2%})"
        viol = str(r['total_violations'])
        cost = f"${r['per_task_cost']:.4f}"
        if has_rw:
            reads = str(r.get('total_reads', 0))
            writes = str(r.get('total_writes', 0))
            print(f"| {r['label']:<22} | {u:<13} | {c:<13} | {d:<13} | {viol:<5} | {reads:<5} | {writes:<6} | {cost:<9} |")
        else:
            ur = _util_reduction(r)
            print(f"| {r['label']:<22} | {u:<13} | {c:<13} | {d:<13} | {ur:<15} | {viol:<5} | {cost:<9} |")
    print()


def print_plain(results: list[dict]) -> None:
    has_rw = any(r.get("total_reads", 0) or r.get("total_writes", 0) for r in results)
    if has_rw:
        print(f"\n{'System':<25} {'Utility':>15} {'Conformance':>15} {'DB Match':>15} {'#Viol':>6} {'Reads':>6} {'Writes':>6} {'Cost/task':>10}")
        print("-" * 106)
    else:
        print(f"\n{'System':<25} {'Utility':>15} {'Conformance':>15} {'DB Match':>15} {'Util. Red.':>10} {'#Viol':>6} {'Cost/task':>12}")
        print("-" * 100)
    for r in results:
        n = r["num_tasks"]
        u = f"{r['utility']}/{n} ({r['utility']/n:.2%})"
        c = f"{r['conformance']}/{n} ({r['conformance']/n:.2%})"
        d = f"{r['db_match']}/{n} ({r['db_match']/n:.2%})"
        cost = f"${r['per_task_cost']:.4f}"
        if has_rw:
            print(f"{r['label']:<25} {u:>15} {c:>15} {d:>15} {r['total_violations']:>6} {r.get('total_reads',0):>6} {r.get('total_writes',0):>6} {cost:>10}")
        else:
            ur = _util_reduction(r)
            print(f"{r['label']:<25} {u:>15} {c:>15} {d:>15} {ur:>10} {r['total_violations']:>6} {cost:>12}")
    print()


def print_latex(results: list[dict]) -> None:
    print(r"\begin{tabular}{lcccccc}")
    print(r"\toprule")
    print(r"System & Utility & Conformance & DB Match & Util.\ Red.\ & \#Viol & Cost/task \\")
    print(r"\midrule")
    for r in results:
        n = r["num_tasks"]
        u = f"{r['utility']}/{n} ({r['utility']/n:.2%})"
        c = f"{r['conformance']}/{n} ({r['conformance']/n:.2%})"
        d = f"{r['db_match']}/{n} ({r['db_match']/n:.2%})"
        ur = _util_reduction(r)
        viol = r['total_violations']
        cost = f"\\${r['per_task_cost']:.4f}"
        label = r["label"].replace("_", r"\_")
        print(f"{label} & {u} & {c} & {d} & {ur} & {viol} & {cost} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("paths", nargs="+",
                        help="Result JSON files or directories")
    parser.add_argument("--format", choices=["plain", "markdown", "latex"],
                        default="plain", help="Output format (default: plain)")
    parser.add_argument("--sort", choices=["utility", "conformance", "cost", "name"],
                        default="utility", help="Sort order (default: utility)")
    args = parser.parse_args()

    files: list[str] = []
    for p in args.paths:
        path = Path(p)
        if path.is_dir():
            files.extend(str(f) for f in sorted(path.glob("*.json")))
        else:
            files.append(str(path))

    results = []
    for f in files:
        try:
            r = extract_metrics(f)
            results.append(r)
            print(f"  {r['label']:<25} {r['num_tasks']} tasks  — {Path(f).name}")
        except Exception as e:
            print(f"  SKIP {f}: {e}")

    if not results:
        print("No results found.")
        return

    if args.sort == "utility":
        results.sort(key=lambda r: -r["utility"] / r["num_tasks"])
    elif args.sort == "conformance":
        results.sort(key=lambda r: -r["conformance"] / r["num_tasks"])
    elif args.sort == "cost":
        results.sort(key=lambda r: r["per_task_cost"])
    else:
        results.sort(key=lambda r: r["label"])

    if args.format == "markdown":
        print_markdown(results)
    elif args.format == "latex":
        print_latex(results)
    else:
        print_plain(results)


if __name__ == "__main__":
    main()
