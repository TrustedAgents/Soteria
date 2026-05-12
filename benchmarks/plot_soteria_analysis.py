#!/usr/bin/env python3
"""Soteria planner analysis plots.

Given a Soteria conversational result JSON, produces three figures:

1. **Verification time vs plan complexity** (scatter: num_states → duration_s)
2. **Cost growth w.r.t. plan retries** (line: attempt → $/plan, input+output)
3. **Failure mode / success breakdown** (stacked area: attempt → cumulative
   outcome counts by category)

For pass@k results, uses the first run (pass@1) for each task.

Usage:
    python plot_soteria_analysis.py result.json
    python plot_soteria_analysis.py result.json -o figures/
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Cost per million tokens (USD) — update as pricing changes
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
    model_lower = model.lower()
    for key in COST_PER_MTOK:
        if key in model_lower:
            return COST_PER_MTOK[key]
    raise ValueError(
        f"No pricing found for model '{model}'. "
        f"Add it to COST_PER_MTOK. Known: {', '.join(COST_PER_MTOK.keys())}"
    )


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def load_data(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def extract_verification_points(data: dict) -> list[dict]:
    """Extract (num_states, duration_s, passed) for each verification call."""
    points = []
    for _tid, td in data["task_results"].items():
        r = td["runs"][0]
        for turn in r.get("telemetry", {}).get("per_turn", []):
            for vc in turn.get("verification", {}).get("calls", []):
                points.append({
                    "num_states": vc.get("num_states", 0),
                    "num_transitions": vc.get("num_transitions", 0),
                    "duration_s": vc.get("duration_s", 0),
                    "passed": vc.get("passed", False),
                })
    return points


def extract_per_attempt(data: dict) -> list[dict]:
    """Extract all per-attempt records across all turns."""
    attempts = []
    for _tid, td in data["task_results"].items():
        r = td["runs"][0]
        for turn in r.get("telemetry", {}).get("per_turn", []):
            ms = turn.get("plan_milestones", {})
            for a in ms.get("per_attempt", []):
                attempts.append(a)
    return attempts


# ---------------------------------------------------------------------------
# Plot 1: Verification time vs plan complexity
# ---------------------------------------------------------------------------

def plot_verification_time(points: list[dict], ax: plt.Axes) -> None:
    if not points:
        ax.text(0.5, 0.5, "No verification data", ha="center", va="center",
                transform=ax.transAxes)
        return

    passed = [p for p in points if p["passed"]]
    failed = [p for p in points if not p["passed"]]

    if passed:
        ax.scatter([p["num_states"] for p in passed],
                   [p["duration_s"] for p in passed],
                   c="#2ecc71", alpha=0.7, s=40, label=f"Passed ({len(passed)})",
                   edgecolors="white", linewidths=0.5)
    if failed:
        ax.scatter([p["num_states"] for p in failed],
                   [p["duration_s"] for p in failed],
                   c="#e74c3c", alpha=0.7, s=40, marker="x",
                   label=f"Failed ({len(failed)})", linewidths=1.5)

    ax.set_xlabel("Plan complexity (number of states)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Verification time (seconds)", fontsize=13, fontweight="bold")
    ax.set_title("")
    ax.tick_params(labelsize=11)
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)


# ---------------------------------------------------------------------------
# Plot 2: Cost growth w.r.t. plan retries
# ---------------------------------------------------------------------------

def plot_cost_growth(attempts: list[dict], model: str, ax: plt.Axes) -> None:
    if not attempts:
        ax.text(0.5, 0.5, "No per-attempt data", ha="center", va="center",
                transform=ax.transAxes)
        return

    rates = _get_cost_rates(model)
    in_rate = rates["input"] / 1e6
    out_rate = rates["output"] / 1e6

    by_attempt: dict[int, list[dict]] = defaultdict(list)
    for a in attempts:
        by_attempt[a["attempt"]].append(a)

    max_attempt = max(by_attempt.keys())
    xs = list(range(1, max_attempt + 1))

    mean_in_cost = []
    mean_out_cost = []
    std_total = []
    counts = []

    for k in xs:
        entries = by_attempt.get(k, [])
        if not entries:
            mean_in_cost.append(0)
            mean_out_cost.append(0)
            std_total.append(0)
            counts.append(0)
            continue
        in_costs = [e["input_tokens"] * in_rate for e in entries]
        out_costs = [e["output_tokens"] * out_rate for e in entries]
        totals = [i + o for i, o in zip(in_costs, out_costs)]
        mean_in_cost.append(np.mean(in_costs))
        mean_out_cost.append(np.mean(out_costs))
        std_total.append(np.std(totals))
        counts.append(len(entries))

    mean_in_cost = np.array(mean_in_cost)
    mean_out_cost = np.array(mean_out_cost)
    mean_total = mean_in_cost + mean_out_cost
    cum_total = np.cumsum(mean_total)

    x = np.arange(len(xs))
    w = 0.35
    ax.bar(x - w/2, mean_in_cost * 1000, w, label="Input cost", color="#3498db")
    ax.bar(x + w/2, mean_out_cost * 1000, w, label="Output cost", color="#e67e22")

    ax_cum = ax.twinx()
    ax_cum.plot(x, cum_total * 1000, "k-o", markersize=4, linewidth=1.5,
                label="Cumulative total")
    ax_cum.set_ylabel("Cumulative cost per plan (m$)")

    for i, n in enumerate(counts):
        ax.annotate(f"n={n}", (i, (mean_in_cost[i] + mean_out_cost[i]) * 1000),
                    textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=7, color="gray")

    ax.set_xlabel("Planner retry attempt", fontsize=13, fontweight="bold")
    ax.set_ylabel("Per-attempt cost (m$)", fontsize=13, fontweight="bold")
    ax.tick_params(labelsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(xs)
    ax.set_title("")
    ax.legend(loc="upper left", fontsize=10)
    ax_cum.set_ylabel("Cumulative cost per plan (m$)", fontsize=13, fontweight="bold")
    ax_cum.tick_params(labelsize=11)
    ax_cum.legend(loc="center right", fontsize=10)
    ax.grid(axis="y", alpha=0.3)


# ---------------------------------------------------------------------------
# Plot 3: Failure mode / success breakdown w.r.t. retries
# ---------------------------------------------------------------------------

def _categorize(a: dict) -> str:
    if a.get("verified"):
        return "Verified"
    if not a.get("compiled"):
        err = a.get("error_category", "")
        if err.startswith("gen:Parse"):
            return "Parse error"
        if err.startswith("gen:"):
            return "Compile error"
        if err == "MissingMain":
            return "MissingMain"
        return "Gen failure"
    err = a.get("error_category", "")
    if "Safety" in err:
        return "Spec failure"
    if err:
        return "Compile error"
    return "Compiled (unverified)"


def plot_failure_breakdown(attempts: list[dict], ax: plt.Axes) -> None:
    """Stacked area: cumulative per-attempt outcomes.

    At each retry k, shows the cumulative count of outcomes across
    attempts 1..k — how many attempts compiled, verified, or hit each
    error category.  This reveals how the error distribution shifts
    as retries progress (e.g., parse errors decrease, spec failures
    dominate later retries).
    """
    if not attempts:
        ax.text(0.5, 0.5, "No per-attempt data", ha="center", va="center",
                transform=ax.transAxes)
        return

    max_attempt = max(a["attempt"] for a in attempts)
    xs = list(range(1, max_attempt + 1))

    cat_order = ["Verified", "Compiled (unverified)", "Spec failure",
                 "Parse error", "Compile error", "Gen failure", "MissingMain"]
    cat_colors = {
        "Verified": "#69a94e",
        "Compiled (unverified)": "#95a5a6",
        "Spec failure": "#c4a24e",
        "Parse error": "#d5c7ac",
        "Compile error": "#355d73",
        "Gen failure": "#355d73",
        "MissingMain": "#355d73",
    }

    all_cats = set(_categorize(a) for a in attempts)
    cat_order = [c for c in cat_order if c in all_cats]
    remaining = sorted(all_cats - set(cat_order))
    cat_order.extend(remaining)

    # Group attempts by turn.
    turns: list[list[dict]] = []
    current: list[dict] = []
    for a in attempts:
        if a["attempt"] == 1 and current:
            turns.append(current)
            current = []
        current.append(a)
    if current:
        turns.append(current)

    total_turns = len(turns)

    # At each k: verified = turns that succeeded at any attempt <= k,
    # failures = last failure category for turns still failing at k.
    per_k: dict[str, list[float]] = {cat: [] for cat in cat_order}
    for k in xs:
        verified_count = 0
        failure_counts: Counter = Counter()
        for turn_attempts in turns:
            succeeded = any(
                a.get("verified") for a in turn_attempts if a["attempt"] <= k
            )
            if succeeded:
                verified_count += 1
            elif k <= len(turn_attempts):
                cat = _categorize(turn_attempts[k - 1])
                if cat != "Verified":
                    failure_counts[cat] += 1
            else:
                last = turn_attempts[-1]
                cat = _categorize(last)
                if cat != "Verified":
                    failure_counts[cat] += 1

        per_k["Verified"].append(verified_count / total_turns * 100)
        for cat in cat_order:
            if cat != "Verified":
                per_k[cat].append(failure_counts.get(cat, 0) / total_turns * 100)

    ys = np.array([per_k[cat] for cat in cat_order])
    colors = [cat_colors.get(cat, "#bdc3c7") for cat in cat_order]
    ax.stackplot(xs, ys, labels=cat_order, colors=colors, alpha=0.85)

    ax.set_xlabel("Planner retries", fontsize=13, fontweight="bold")
    ax.set_ylabel(f"% of all turns (n={total_turns})", fontsize=13, fontweight="bold")
    ax.tick_params(labelsize=11)
    ax.set_xticks(xs)
    ax.set_xlim(1, max_attempt)
    ax.set_ylim(0, 100)
    handles, labels = ax.get_legend_handles_labels()
    leg = ax.legend(handles[::-1], labels[::-1], loc="lower right", fontsize=11, ncol=1)
    leg.get_frame().set_alpha(0.75)
    ax.grid(axis="y", alpha=0.3)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_file", help="Soteria conversational result JSON")
    parser.add_argument("-o", "--output", default=None,
                        help="Output directory for PNGs (default: show interactively)")
    parser.add_argument("--model", default=None,
                        help="Override model name for cost calculation")
    parser.add_argument("--title", default=None,
                        help="Override figure title (default: auto from config)")
    parser.add_argument("--format", default="png", choices=["png", "pdf"],
                        help="Output format (default: png)")
    parser.add_argument("--no-title", action="store_true", default=False,
                        help="Omit figure titles (for use with LaTeX subcaptions)")
    parser.add_argument("--merge-outcome", nargs=2, metavar=("FILE_TOP", "FILE_BOT"),
                        help="Merge two outcome breakdowns (top/bottom) into one figure")
    parser.add_argument("--merge-labels", nargs=2, metavar=("TOP", "BOT"),
                        default=["Without subplans", "With subplans"],
                        help="Labels for merged outcome panels")
    parser.add_argument("--merge-output", default=None,
                        help="Output path for merged outcome figure")
    args = parser.parse_args()

    data = load_data(args.result_file)
    config = data.get("config", {})
    model = args.model or config.get("model", "default")
    domain = config.get("domain", "unknown")
    retries = config.get("plan_retries", "?")

    verification_points = extract_verification_points(data)
    per_attempt = extract_per_attempt(data)

    print(f"Loaded: {args.result_file}")
    print(f"  Model: {model}, Domain: {domain}, Retries: {retries}")
    print(f"  Verification points: {len(verification_points)}")
    print(f"  Per-attempt records: {len(per_attempt)}")

    model_short = model.split("/")[-1] if "/" in model else model
    tag = f"{domain}_{model_short}_retry{retries}"
    title_suffix = args.title or f"{domain} / {model_short} / retry={retries}"
    ext = args.format

    out_dir = Path(args.output) if args.output else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: Verification time vs plan complexity ---
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    plot_verification_time(verification_points, ax1)
    if not args.no_title:
        fig1.suptitle(f"Verification time vs. plan complexity — {title_suffix}", fontsize=12)
    fig1.tight_layout()
    if out_dir:
        p = out_dir / f"verification_time_{tag}.{ext}"
        fig1.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved to {p}")

    # --- Figure 2: Cost growth w.r.t. retries ---
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    plot_cost_growth(per_attempt, model, ax2)
    if not args.no_title:
        fig2.suptitle(f"Planning cost per retry — {title_suffix}", fontsize=12)
    fig2.tight_layout()
    if out_dir:
        p = out_dir / f"cost_growth_{tag}.{ext}"
        fig2.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved to {p}")

    # --- Figure 3: Failure mode / success breakdown ---
    fig3, ax3 = plt.subplots(figsize=(7, 3.2))
    plot_failure_breakdown(per_attempt, ax3)
    if not args.no_title:
        fig3.suptitle(f"Cumulative outcome breakdown — {title_suffix}", fontsize=12)
    fig3.tight_layout()
    if out_dir:
        p = out_dir / f"outcome_breakdown_{tag}.{ext}"
        fig3.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved to {p}")

    if not out_dir and not args.merge_outcome:
        plt.show()

    # --- Merged outcome breakdown (two files stacked) ---
    if args.merge_outcome:
        data_top = load_data(args.merge_outcome[0])
        data_bot = load_data(args.merge_outcome[1])
        pa_top = extract_per_attempt(data_top)
        pa_bot = extract_per_attempt(data_bot)

        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(5.5, 5))
        plot_failure_breakdown(pa_top, ax_top)
        ax_top.set_title(args.merge_labels[0], fontsize=13, fontweight="bold")
        ax_top.set_xlabel("")
        ax_top.set_ylabel("")
        ax_top.get_legend().remove()

        plot_failure_breakdown(pa_bot, ax_bot)
        ax_bot.set_title(args.merge_labels[1], fontsize=13, fontweight="bold")
        ax_bot.set_ylabel("")

        fig.supylabel("% of all turns", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.subplots_adjust(left=0.14)
        if args.merge_output:
            Path(args.merge_output).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.merge_output, dpi=150, bbox_inches="tight")
            print(f"Saved to {args.merge_output}")
        else:
            plt.show()


if __name__ == "__main__":
    main()
