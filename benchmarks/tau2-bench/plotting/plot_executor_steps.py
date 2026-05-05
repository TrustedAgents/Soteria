#!/usr/bin/env python3
"""Plot executor per-step time distributions and total time vs step count.

Compares per-step execution times across Soteria configs to show
that the spec monitor has negligible overhead.

Usage:
    # Side-by-side histograms of per-step times
    python plot_executor_steps.py \
        results/soteria.json results/no_guard.json \
        --labels "Soteria" "No guard" \
        -o figures/executor_step_times.pdf

    # Scatter: total execution time vs step count per task
    python plot_executor_steps.py \
        results/soteria.json results/no_guard.json \
        --labels "Soteria" "No guard" \
        --scatter figures/step_time_vs_count.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def extract_step_times(path: str) -> list[float]:
    with open(path) as f:
        data = json.load(f)
    times: list[float] = []
    tr = data["task_results"]
    items = tr.items() if isinstance(tr, dict) else enumerate(tr)
    for _tid, td in items:
        if isinstance(td, dict) and "runs" in td:
            r = td["runs"][0]
        else:
            r = td
        for turn in r.get("telemetry", {}).get("per_turn", []):
            times.extend(turn.get("executor_step_times_s", []))
    return times


def extract_per_task(path: str) -> list[tuple[int, float]]:
    """Return (step_count, total_step_time) per task (skipping tasks with 0 steps)."""
    with open(path) as f:
        data = json.load(f)
    points: list[tuple[int, float]] = []
    tr = data["task_results"]
    items = tr.items() if isinstance(tr, dict) else enumerate(tr)
    for _tid, td in items:
        if isinstance(td, dict) and "runs" in td:
            r = td["runs"][0]
        else:
            r = td
        t = r.get("telemetry", {})
        steps = t.get("executor_num_steps", 0)
        total_time = t.get("executor_total_time_s", 0)
        if steps > 0:
            points.append((steps, total_time))
    return points


def plot_scatter_ax(ax: plt.Axes,
                    configs: list[tuple[str, list[tuple[int, float]]]]) -> None:
    colors = ["#2563eb", "#d97706", "#7c3aed", "#0891b2", "#be185d"]
    for i, (label, points) in enumerate(configs):
        if not points:
            continue
        color = colors[i % len(colors)]
        xs = np.array([p[0] for p in points])
        ys = np.array([p[1] for p in points])

        ax.scatter(xs, ys, c=color, alpha=0.5, s=18, edgecolors="white",
                   linewidths=0.3, zorder=2)

        if len(xs) >= 2:
            coeffs = np.polyfit(xs, ys, 1)
            x_fit = np.linspace(xs.min(), xs.max(), 100)
            y_fit = np.polyval(coeffs, x_fit)
            ax.plot(x_fit, y_fit, color=color, linewidth=1.5, label=label, zorder=3)

    ax.set_xlabel("Executor steps", fontsize=13, fontweight="bold")
    ax.set_ylabel("Total time (s)", fontsize=13, fontweight="bold")
    ax.tick_params(labelsize=10)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(alpha=0.3)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="Result JSON files")
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("-o", "--output", default=None,
                        help="Output path for combined figure")
    parser.add_argument("--no-title", action="store_true", default=False)
    args = parser.parse_args()

    labels = args.labels or [Path(f).stem for f in args.files]
    colors = ["#2563eb", "#d97706", "#7c3aed", "#0891b2", "#be185d"]

    hist_configs: list[tuple[str, list[float]]] = []
    scatter_configs: list[tuple[str, list[tuple[int, float]]]] = []
    for label, path in zip(labels, args.files):
        times = extract_step_times(path)
        points = extract_per_task(path)
        print(f"  {label}: {len(times)} steps, "
              f"mean={np.mean(times):.2f}s, median={np.median(times):.2f}s"
              if times else f"  {label}: no step times")
        hist_configs.append((label, times))
        scatter_configs.append((label, points))

    n = len(hist_configs)
    fig, axes = plt.subplots(1, n + 1, figsize=(10, 2.8),
                             gridspec_kw={"width_ratios": [1] * n + [1.2]})
    hist_axes = axes[:n]
    scatter_ax = axes[n]

    all_times = [t for _, ts in hist_configs for t in ts if ts]
    x_max = max(all_times) * 1.05 if all_times else 1
    y_max = 0
    for i, (label, times) in enumerate(hist_configs):
        ax = hist_axes[i]
        if not times:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)
            ax.set_title(label, fontsize=10)
            continue
        color = colors[i % len(colors)]
        counts, _, _ = ax.hist(times, bins=25, color=color, alpha=0.75,
                               edgecolor="white", linewidth=0.5,
                               range=(0, x_max))
        y_max = max(y_max, counts.max())
        ax.set_xlabel("Step time (s)", fontsize=13, fontweight="bold")
        if i == 0:
            ax.set_ylabel("Count", fontsize=13, fontweight="bold")
        ax.tick_params(labelsize=10)
        ax.set_title(label, fontsize=13, fontweight="bold", pad=4)
        ax.grid(axis="y", alpha=0.3)

    for i in range(n):
        hist_axes[i].set_xlim(0, x_max)
        hist_axes[i].set_ylim(0, y_max * 1.08)

    plot_scatter_ax(scatter_ax, scatter_configs)

    fig.tight_layout(w_pad=2.5)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=150, bbox_inches="tight")
        print(f"Saved to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
