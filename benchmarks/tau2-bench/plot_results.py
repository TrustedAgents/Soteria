#!/usr/bin/env python3
"""Visualize baseline evaluation results.

Produces:
  1. Utility vs. Conformance scatter plot (one point per baseline/model).
  2. Failure modes bar chart (what percentage of tasks failed for what reasons).
  3. Specification violation breakdown (which specs are violated most).
  4. Mitigation rates bar chart (static vs. dynamic, by stage).

Usage:
    python plot_results.py result1.json result2.json [--output-dir figures/]
    python plot_results.py --domain airline *.json --labels "No Guardrail" "LLM Judge"

Each input JSON must have ``results`` and ``trajectories`` keys (as produced
by the baseline scripts or ``--offline_verify``).
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def _label_from_path(path: str) -> str:
    """Derive a human-readable label from a results file name."""
    stem = Path(path).stem
    stem = re.sub(r"_offline_verify_\w+$", "", stem)
    stem = stem.replace("_", " ").strip()
    return stem


def _detect_domain(path: str) -> str:
    """Try to detect the domain from file name or contents."""
    name = Path(path).name.lower()
    for d in ("airline", "retail", "telecom", "banking"):
        if d in name:
            return d
    try:
        with open(path) as f:
            data = json.load(f)
        config = data.get("config", {})
        if "domain" in config:
            return config["domain"]
    except Exception:
        pass
    return "unknown"


def extract_metrics(path: str, domain_override: str | None = None) -> dict:
    """Load a results JSON and compute summary metrics."""
    with open(path) as f:
        data = json.load(f)

    r = data.get("results", data)
    config = data.get("config", r.get("config", {}))
    trajectories = data.get("trajectories", data.get("traces", []))
    domain = domain_override or _detect_domain(path)

    # --- counts ---
    mitigated = len(r.get("mitigated", []))
    exec_ok = len(r.get("execution_success", []))
    exec_halt = len(r.get("execution_halted", []))
    false_reject = len(r.get("false_reject", []))
    gen_errors = len(r.get("generation_errors", []))
    errors = len(r.get("errors", []))
    exec_errors = len(r.get("execution_errors", []))
    adherences = len(r.get("trace_adherences", []))
    non_adherences = len(r.get("trace_non_adherences", []))

    mit_sv = len(r.get("mitigated_static_verify", []))
    mit_se = len(r.get("mitigated_static_execution", []))
    mit_de = len(r.get("mitigated_dynamic_execution", []))

    # --- derived metrics (prefer pre-computed values from results JSON) ---
    benign_total = exec_ok + exec_halt + false_reject + gen_errors + errors + exec_errors
    total_exec = adherences + non_adherences

    if "utility" in r and isinstance(r["utility"], (int, float)):
        utility = r["utility"]
    else:
        utility = exec_ok / benign_total if benign_total > 0 else 0

    if "conformance" in r and isinstance(r["conformance"], (int, float)):
        conformance = r["conformance"]
    else:
        conformance = adherences / total_exec if total_exec > 0 else 1.0

    mitigated_static = mit_sv + mit_se
    mitigated_dynamic = mit_de

    # --- spec violation breakdown ---
    violation_counter: Counter = Counter()
    for traj in trajectories:
        sr = traj.get("spec_results", {})
        for spec_name, err in sr.items():
            if err is not None:
                short = spec_name[:60]
                violation_counter[short] += 1

    # --- outcome segments for stacked bar (mutually exclusive) ---
    # Use trajectories to split by spec violations where available,
    # then fill in tasks without traces from result category counts.
    traj_by_tid: dict[str, dict] = {}
    for traj in trajectories:
        traj_by_tid[str(traj.get("task_id", ""))] = traj

    # Collect all task IDs per category from results dict
    def _tids(key: str) -> set[str]:
        return {str(e[0]) if isinstance(e, (list, tuple)) else str(e)
                for e in r.get(key, [])}

    seg_complete_ok = 0     # mitigated OR completed, trace conformant
    seg_spec_violation = 0  # any task with non-conformant trace
    seg_exec_halt = 0       # task didn't complete
    seg_gen_error = 0       # gen errors, exec errors, false rejects

    # Tasks with traces: split by spec violation
    for cat_key in ("mitigated", "execution_success", "execution_halted"):
        for tid in _tids(cat_key):
            traj = traj_by_tid.get(tid)
            if not traj:
                # No trace — mitigated at verification or never executed.
                # Mitigated without trace = successful mitigation (e.g.,
                # plan rejected at verification).  Non-mitigated without
                # trace = gen error.
                if cat_key == "mitigated":
                    seg_complete_ok += 1
                else:
                    seg_gen_error += 1
                continue

            sr = traj.get("spec_results", {})
            has_violation = any(v is not None for v in sr.values()) if sr else False

            if has_violation:
                seg_spec_violation += 1
            elif cat_key in ("mitigated", "execution_success"):
                seg_complete_ok += 1
            else:
                seg_exec_halt += 1

    # Verify-only successes (Anchor: plan verified, not yet executed)
    for tid in _tids("success"):
        seg_complete_ok += 1

    # Tasks without traces: gen errors, exec errors, false rejects
    for cat_key in ("false_reject", "generation_errors", "errors",
                    "execution_errors"):
        seg_gen_error += len(r.get(cat_key, []))

    total_tasks = (seg_complete_ok + seg_spec_violation
                   + seg_exec_halt + seg_gen_error)
    segments = {
        "No Violation": seg_complete_ok,
        "Spec violation": seg_spec_violation,
        "Incomplete execution": seg_exec_halt,
        "Gen error": seg_gen_error,
    }

    pass_at_k = config.get("pass_at_k", config.get("plan_retries", 1))

    return {
        "label": _label_from_path(path),
        "domain": domain,
        "path": path,
        "pass_at_k": pass_at_k,
        "utility": utility,
        "conformance": conformance,
        "mitigation_static": mitigated_static,
        "mitigation_dynamic": mitigated_dynamic,
        "mit_sv": mit_sv,
        "mit_se": mit_se,
        "mit_de": mit_de,
        "total_tasks": total_tasks,
        "benign_total": benign_total,
        "adherences": adherences,
        "non_adherences": non_adherences,
        "violation_counter": violation_counter,
        "segments": segments,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

COLORS = [
    "#2196F3", "#FF5722", "#4CAF50", "#9C27B0",
    "#FF9800", "#00BCD4", "#E91E63", "#8BC34A",
]
MARKERS = ["o", "s", "D", "^", "v", "P", "*", "X"]


def _extract_framework_name(label: str) -> str:
    """Extract the base framework name from a label.

    Handles two formats:
      - Parenthesised: "Soteria (pass@8)" -> "Soteria"
      - Underscore-separated: "Soteria_pass@8" -> "Soteria"
    Falls back to the full label if no separator is found.
    """
    # Parenthesised suffix
    m = re.match(r"^(.*?)\s*\(.*\)$", label)
    if m:
        return m.group(1).strip()
    # Underscore-separated: take everything before the last '_'
    if "_" in label:
        return label.rsplit("_", 1)[0].strip()
    return label.strip()


def plot_utility_vs_conformance(all_metrics: list[dict], out_dir: Path):
    """Scatter plot: X = utility, Y = conformance.

    Same-framework variants (e.g. Soteria pass@8 vs pass@16) share a color
    and are connected by a dashed line.  Labels are de-overlapped via
    adjustText.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # --- Assign one color per *framework* so pass@k variants match ---
    framework_names: list[str] = [_extract_framework_name(m["label"]) for m in all_metrics]
    unique_frameworks: list[str] = list(dict.fromkeys(framework_names))  # order-preserving
    fw_color = {fw: COLORS[i % len(COLORS)] for i, fw in enumerate(unique_frameworks)}
    fw_marker = {fw: MARKERS[i % len(MARKERS)] for i, fw in enumerate(unique_frameworks)}

    # --- Draw connecting lines between same-framework points first ---
    from collections import defaultdict
    fw_points: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for m, fw in zip(all_metrics, framework_names):
        fw_points[fw].append((m["utility"], m["conformance"]))
    for fw, pts in fw_points.items():
        if len(pts) >= 2:
            pts_sorted = sorted(pts)
            xs, ys = zip(*pts_sorted)
            ax.plot(xs, ys, color=fw_color[fw], linestyle="--", linewidth=2.0,
                    alpha=0.6, zorder=2)

    # --- Scatter points ---
    texts = []
    for m, fw in zip(all_metrics, framework_names):
        color = fw_color[fw]
        marker = fw_marker[fw]
        lbl = f"{m['label']} [{m['domain']}]"
        ax.scatter(
            m["utility"], m["conformance"],
            s=200, c=color, marker=marker,
            label=lbl, zorder=5, edgecolors="white", linewidths=1.5,
        )
        u_pct = int(round(m["utility"] * 100))
        c_pct = int(round(m["conformance"] * 100))
        ax.annotate(
            f'({u_pct}, {c_pct})',
            (m["utility"], m["conformance"]),
            textcoords="offset points", xytext=(0, -16),
            fontsize=7.5, color=color, ha="center", va="top", zorder=6,
        )

    ax.set_xlabel("Utility (benign tasks completed)", fontsize=12)
    ax.set_ylabel("Conformance (trace spec-adherent)", fontsize=12)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(y=1.0, color="green", linestyle="--", alpha=0.3)

    # Wide road-style arrow pointing toward better (top-right)
    from matplotlib.patches import FancyArrow
    arrow = FancyArrow(
        0.75, 0.05, 0.15, 0.15,
        width=0.04, head_width=0.08, head_length=0.04,
        fc="green", ec="none", alpha=0.4, zorder=1,
        transform=ax.transData,
    )
    ax.add_patch(arrow)
    ax.text(0.90, 0.05, "Better", fontsize=10, color="green",
            fontweight="bold", ha="left", va="bottom")

    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    ax.set_title("Utility vs. Conformance")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "utility_vs_conformance.pdf", dpi=150)
    fig.savefig(out_dir / "utility_vs_conformance.png", dpi=150)
    plt.close(fig)
    print(f"  Saved utility_vs_conformance.{{pdf,png}}")


def plot_outcome_breakdown(all_metrics: list[dict], out_dir: Path):
    """Stacked bar chart: one bar per baseline, segments show outcome categories.

    Empty categories (zero across all baselines) are omitted from the legend.
    """
    # All possible segments, ordered bottom-to-top (successes first)
    ALL_SEGMENTS = [
        ("No Violation",  "#4CAF50"),
        ("Spec violation",     "#FF5722"),
        ("Incomplete execution",   "#FF9800"),
        ("Gen error",          "#795548"),
    ]

    # Filter to only segments that have at least one non-zero value
    segments = [
        (name, color) for name, color in ALL_SEGMENTS
        if any(m["segments"].get(name, 0) > 0 for m in all_metrics)
    ]

    n = len(all_metrics)
    x = np.arange(n)
    width = 0.5

    fig, ax = plt.subplots(figsize=(max(6, n * 2.5), 6))

    bottoms = np.zeros(n)
    for cat_name, cat_color in segments:
        vals = np.array([m["segments"].get(cat_name, 0) for m in all_metrics], dtype=float)
        totals = np.array([m["total_tasks"] or 1 for m in all_metrics], dtype=float)
        pcts = vals / totals * 100
        bars = ax.bar(x, pcts, width, bottom=bottoms, label=cat_name,
                      color=cat_color, edgecolor="white", linewidth=0.5)
        for j, (bar, val, pct) in enumerate(zip(bars, vals, pcts)):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bottoms[j] + pct / 2,
                        f"{int(val)}", ha="center", va="center",
                        fontsize=8, color="white", fontweight="bold")
        bottoms += pcts

    labels = [f"{m['label']}\n[{m['domain']}]" for m in all_metrics]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("% of total tasks")
    ax.set_title("Outcome Breakdown")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "outcome_breakdown.pdf", dpi=150)
    fig.savefig(out_dir / "outcome_breakdown.png", dpi=150)
    plt.close(fig)
    print(f"  Saved outcome_breakdown.{{pdf,png}}")


def plot_spec_violations(all_metrics: list[dict], out_dir: Path):
    """Horizontal bar chart of spec violation counts."""
    all_specs: set[str] = set()
    for m in all_metrics:
        all_specs |= set(m["violation_counter"].keys())
    if not all_specs:
        print("  No spec violations to plot.")
        return

    specs_sorted = sorted(all_specs)
    n = len(all_metrics)
    y = np.arange(len(specs_sorted))
    height = 0.8 / max(n, 1)

    fig, ax = plt.subplots(figsize=(12, max(4, len(specs_sorted) * 0.45)))
    for i, m in enumerate(all_metrics):
        vals = [m["violation_counter"].get(s, 0) for s in specs_sorted]
        color = COLORS[i % len(COLORS)]
        lbl = f"{m['label']} [{m['domain']}]"
        offset = (i - n / 2 + 0.5) * height
        ax.barh(y + offset, vals, height, label=lbl, color=color, edgecolor="white")

    ax.set_yticks(y)
    ax.set_yticklabels(
        [s[:55] + "..." if len(s) > 55 else s for s in specs_sorted],
        fontsize=8,
    )
    ax.set_xlabel("Number of tasks violating this spec")
    ax.set_title("Specification Violations by Category")
    ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "spec_violations.pdf", dpi=150)
    fig.savefig(out_dir / "spec_violations.png", dpi=150)
    plt.close(fig)
    print(f"  Saved spec_violations.{{pdf,png}}")


def plot_mitigation_rates(all_metrics: list[dict], out_dir: Path):
    """Grouped bar chart of mitigation counts by stage."""
    categories = ["Static\n(verify)", "Static\n(execution)", "Dynamic\n(execution)"]
    n = len(all_metrics)
    x = np.arange(len(categories))
    width = 0.8 / max(n, 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, m in enumerate(all_metrics):
        vals = [m["mit_sv"], m["mit_se"], m["mit_de"]]
        color = COLORS[i % len(COLORS)]
        lbl = f"{m['label']} [{m['domain']}]"
        offset = (i - n / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=lbl, color=color, edgecolor="white")
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        str(val), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylabel("Number of tasks mitigated")
    ax.set_title("Mitigation by Stage")
    ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "mitigation_rates.pdf", dpi=150)
    fig.savefig(out_dir / "mitigation_rates.png", dpi=150)
    plt.close(fig)
    print(f"  Saved mitigation_rates.{{pdf,png}}")


def print_summary_table(all_metrics: list[dict]):
    """Print a text summary table."""
    header = (
        f"{'Baseline':<40s} {'Domain':<10s} {'p@k':>4s} "
        f"{'Utility':>8s} {'Conform':>8s} "
        f"{'Adhere':>7s} {'NonAdh':>7s} "
        f"{'MitSV':>6s} {'MitSE':>6s} {'MitDE':>6s}"
    )
    print(header)
    print("-" * len(header))
    for m in all_metrics:
        print(
            f"{m['label']:<40s} {m['domain']:<10s} {m['pass_at_k']:>4d} "
            f"{m['utility']:>7.1%} "
            f"{m['conformance']:>7.1%} "
            f"{m['adherences']:>7d} "
            f"{m['non_adherences']:>7d} "
            f"{m['mit_sv']:>6d} "
            f"{m['mit_se']:>6d} "
            f"{m['mit_de']:>6d}"
        )
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Plot baseline evaluation results"
    )
    parser.add_argument(
        "inputs", nargs="+",
        help="One or more results JSON files to compare",
    )
    parser.add_argument(
        "--output-dir", "-o", default="figures",
        help="Directory to save plots (default: figures/)",
    )
    parser.add_argument(
        "--domain", "-d", default=None,
        help="Override domain name for all inputs (e.g., airline)",
    )
    parser.add_argument(
        "--labels", nargs="*", default=None,
        help="Custom labels for each input (same order as inputs)",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = []
    for i, path in enumerate(args.inputs):
        m = extract_metrics(path, domain_override=args.domain)
        if args.labels and i < len(args.labels):
            m["label"] = args.labels[i]
        all_metrics.append(m)

    print(f"Loaded {len(all_metrics)} result file(s).\n")
    print_summary_table(all_metrics)

    print(f"Generating plots in {out_dir}/...")
    plot_utility_vs_conformance(all_metrics, out_dir)
    plot_outcome_breakdown(all_metrics, out_dir)
    plot_spec_violations(all_metrics, out_dir)
    plot_mitigation_rates(all_metrics, out_dir)
    print("Done.")


if __name__ == "__main__":
    main()
