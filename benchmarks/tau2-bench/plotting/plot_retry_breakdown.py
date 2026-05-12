#!/usr/bin/env python3
"""Plot planner/executor token consumption breakdown by retry cap.

Reads a Soteria conversational result file and simulates what would happen
under different planner retry caps (1-8).  Produces a stacked bar chart
showing planner vs executor input/output tokens, plus a line overlay for
the number of verified plans.

Usage:
    python plot_retry_breakdown.py results/conversational/.../result.json
    python plot_retry_breakdown.py result.json --output figures/retry_breakdown.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_turns(path: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    turns = []
    for tid, td in data["task_results"].items():
        r = td["runs"][td.get("best_run", 0)]
        for turn in r.get("telemetry", {}).get("per_turn", []):
            ms = turn.get("plan_milestones", {})
            turns.append({
                "task_id": r["task_id"],
                "turn": turn["turn_index"],
                "attempts": turn.get("planner_attempts", 0),
                "first_compiled": ms.get("first_compiled_attempt", 0) or 999,
                "first_verified": ms.get("first_verified_attempt", 0) or 999,
                "planner_in": turn.get("planner_input_tokens", 0),
                "planner_out": turn.get("planner_output_tokens", 0),
                "executor_in": turn.get("executor_input_tokens", 0),
                "executor_out": turn.get("executor_output_tokens", 0),
            })
    return turns


def simulate_caps(turns: list[dict], max_cap: int = 8):
    results = []
    for cap in range(1, max_cap + 1):
        planner_in = 0
        planner_out = 0
        executor_in = 0
        executor_out = 0
        verified = 0
        compiled = 0

        for t in turns:
            actual = t["attempts"]
            effective = min(actual, cap)
            frac = effective / actual if actual > 0 else 1.0

            planner_in += int(t["planner_in"] * frac)
            planner_out += int(t["planner_out"] * frac)

            if t["first_verified"] <= cap:
                verified += 1
                executor_in += t["executor_in"]
                executor_out += t["executor_out"]
            elif t["first_compiled"] <= cap:
                compiled += 1
                executor_in += t["executor_in"]
                executor_out += t["executor_out"]
            # else: plan never compiled within cap, no execution

            if t["first_compiled"] <= cap:
                compiled += 1  # double-counted with verified above, fix below

        compiled_only = sum(
            1 for t in turns
            if t["first_compiled"] <= cap
        )
        verified = sum(1 for t in turns if t["first_verified"] <= cap)

        results.append({
            "cap": cap,
            "planner_in": planner_in,
            "planner_out": planner_out,
            "executor_in": executor_in,
            "executor_out": executor_out,
            "verified": verified,
            "compiled": compiled_only,
            "total_turns": len(turns),
        })
    return results


def plot(results: list[dict], output: str | None = None, title: str = ""):
    caps = [r["cap"] for r in results]
    planner_in = np.array([r["planner_in"] for r in results]) / 1e6
    planner_out = np.array([r["planner_out"] for r in results]) / 1e3
    executor_in = np.array([r["executor_in"] for r in results]) / 1e6
    executor_out = np.array([r["executor_out"] for r in results]) / 1e3
    verified = [r["verified"] for r in results]
    total = results[0]["total_turns"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Left: Input tokens (millions) ---
    x = np.arange(len(caps))
    w = 0.35
    ax1.bar(x - w/2, planner_in, w, label="Planner input", color="#4C72B0")
    ax1.bar(x + w/2, executor_in, w, label="Executor input", color="#DD8452")
    ax1.set_xlabel("Planner retry cap")
    ax1.set_ylabel("Input tokens (millions)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(caps)
    ax1.legend(loc="upper left")

    ax1_twin = ax1.twinx()
    ax1_twin.plot(x, verified, "k-o", markersize=5, label="Verified plans")
    ax1_twin.set_ylabel(f"Verified plans (of {total})")
    ax1_twin.set_ylim(0, total + 2)
    ax1_twin.legend(loc="upper right")

    ax1.set_title("Input token consumption")

    # --- Right: Output tokens (thousands) ---
    ax2.bar(x - w/2, planner_out, w, label="Planner output", color="#4C72B0")
    ax2.bar(x + w/2, executor_out, w, label="Executor output", color="#DD8452")
    ax2.set_xlabel("Planner retry cap")
    ax2.set_ylabel("Output tokens (thousands)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(caps)
    ax2.legend(loc="upper left")

    ax2_twin = ax2.twinx()
    ax2_twin.plot(x, verified, "k-o", markersize=5, label="Verified plans")
    ax2_twin.set_ylabel(f"Verified plans (of {total})")
    ax2_twin.set_ylim(0, total + 2)
    ax2_twin.legend(loc="upper right")

    ax2.set_title("Output token consumption")

    suptitle = title or "Planner retry cap vs. token cost and verification success"
    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Saved to {output}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_file", help="Soteria conversational result JSON")
    parser.add_argument("--output", "-o", help="Output image path (default: show)")
    parser.add_argument("--title", "-t", default="", help="Plot title")
    parser.add_argument("--max-cap", type=int, default=8, help="Max retry cap to simulate")
    args = parser.parse_args()

    turns = load_turns(args.result_file)
    print(f"Loaded {len(turns)} subgoal turns from {args.result_file}")

    results = simulate_caps(turns, args.max_cap)

    print(f"\n{'Cap':>3}  {'Planner In':>12}  {'Planner Out':>12}  {'Exec In':>12}  {'Exec Out':>10}  {'Verified':>8}  {'Compiled':>8}")
    for r in results:
        print(f"{r['cap']:>3}  {r['planner_in']:>12,}  {r['planner_out']:>12,}  "
              f"{r['executor_in']:>12,}  {r['executor_out']:>10,}  "
              f"{r['verified']:>8}/{r['total_turns']}  {r['compiled']:>8}/{r['total_turns']}")

    plot(results, args.output, args.title)


if __name__ == "__main__":
    main()
