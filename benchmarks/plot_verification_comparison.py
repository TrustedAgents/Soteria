#!/usr/bin/env python3
"""Compare verification time and success rate vs plan complexity across configs.

Given two or more Soteria result files, produces a two-panel figure:
  - Top: verification pass rate (%) by plan complexity (state count bins)
  - Bottom: mean verification time by plan complexity (state count bins)

Usage:
    python plot_verification_comparison.py \
        --labels "With subplan" "No subplan" \
        results/with_subplan.json results/no_subplan.json \
        -o figures/verification_comparison.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def extract_verification_points(path: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    points = []
    for _tid, td in data["task_results"].items():
        r = td["runs"][0]
        for turn in r.get("telemetry", {}).get("per_turn", []):
            for vc in turn.get("verification", {}).get("calls", []):
                points.append({
                    "num_states": vc.get("num_states", 0),
                    "duration_s": vc.get("duration_s", 0),
                    "passed": vc.get("passed", False),
                })
    return points


def bin_points(points: list[dict], bins: list[tuple[int, int]]) -> list[dict]:
    results = []
    for lo, hi in bins:
        in_bin = [p for p in points if lo <= p["num_states"] <= hi]
        n = len(in_bin)
        if n == 0:
            results.append({
                "label": f"{lo}-{hi}",
                "n": 0, "pass_rate": 0, "mean_time": 0, "std_time": 0,
                "times_passed": [], "times_failed": [],
            })
            continue
        passed = [p for p in in_bin if p["passed"]]
        failed = [p for p in in_bin if not p["passed"]]
        times = [p["duration_s"] for p in in_bin]
        results.append({
            "label": f"{lo}-{hi}",
            "n": n,
            "pass_rate": len(passed) / n * 100,
            "mean_time": np.mean(times),
            "std_time": np.std(times),
            "times_passed": [p["duration_s"] for p in passed],
            "times_failed": [p["duration_s"] for p in failed],
        })
    return results


def plot_cdf(configs: list[tuple[str, list[dict]]], output: str | None = None) -> None:
    """CDF of plan complexity (number of states)."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    colors = ["#2563eb", "#d97706", "#7c3aed", "#0891b2", "#be185d"]

    for i, (label, points) in enumerate(configs):
        states = sorted(p["num_states"] for p in points)
        n = len(states)
        if n == 0:
            continue
        xs = np.sort(np.unique(states))
        ys = np.array([np.sum(np.array(states) <= x) for x in xs])
        ax.step(xs, ys, where="post", label=label,
                color=colors[i % len(colors)], linewidth=2)

    ax.set_xlabel("Number of states", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of plans", fontsize=13, fontweight="bold")
    ax.tick_params(labelsize=11)
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Saved to {output}")
    else:
        plt.show()


def plot_combined(configs: list[tuple[str, list[dict]]], output: str | None = None) -> None:
    """Plan complexity CDF (top) + verification time CDF (bottom)."""
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(5.5, 5))
    colors = ["#2563eb", "#d97706", "#7c3aed", "#0891b2", "#be185d"]

    for i, (label, points) in enumerate(configs):
        states = sorted(p["num_states"] for p in points)
        n = len(states)
        if n == 0:
            continue
        xs = np.sort(np.unique(states))
        ys = np.array([np.sum(np.array(states) <= x) for x in xs])
        ax_top.step(xs, ys, where="post", label=label,
                    color=colors[i % len(colors)], linewidth=2)
    ax_top.set_xlabel("Number of states", fontsize=13, fontweight="bold")
    ax_top.set_ylabel("Number of plans", fontsize=13, fontweight="bold")
    ax_top.tick_params(labelsize=11)
    ax_top.legend(fontsize=12)
    ax_top.grid(alpha=0.3)

    for i, (label, points) in enumerate(configs):
        passed = [p for p in points if p["passed"]]
        if not passed:
            continue
        times = np.sort([p["duration_s"] for p in passed])
        n_passed = len(passed)
        ys = np.arange(1, n_passed + 1)
        ax_bot.step(times, ys, where="post", label=label,
                    color=colors[i % len(colors)], linewidth=2)
    ax_bot.set_xlabel("Verification time (seconds)", fontsize=13, fontweight="bold")
    ax_bot.set_ylabel("Plans verified", fontsize=13, fontweight="bold")
    ax_bot.tick_params(labelsize=11)
    ax_bot.legend(fontsize=12)
    ax_bot.grid(alpha=0.3)

    fig.tight_layout()
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Saved to {output}")
    else:
        plt.show()


def plot(configs: list[tuple[str, list[dict]]], bins: list[tuple[int, int]],
         output: str | None = None) -> None:
    """Cumulative verification time chart: x=time, y=# plans verified."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    colors = ["#2563eb", "#d97706", "#7c3aed", "#0891b2", "#be185d"]

    for i, (label, points) in enumerate(configs):
        passed = [p for p in points if p["passed"]]
        if not passed:
            continue
        times = np.sort([p["duration_s"] for p in passed])
        n_passed = len(passed)
        ys = np.arange(1, n_passed + 1)
        ax.step(times, ys, where="post",
                label=label,
                color=colors[i % len(colors)], linewidth=2)

    ax.set_xlabel("Verification time (seconds)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of plans verified", fontsize=13, fontweight="bold")
    ax.tick_params(labelsize=11)
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Saved to {output}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="Soteria result JSON files")
    parser.add_argument("--labels", nargs="+", default=None,
                        help="Labels for each file (default: filenames)")
    parser.add_argument("-o", "--output", default=None, help="Output image path")
    parser.add_argument("--bins", default="2-5,6-10,11-15,16-20",
                        help="Comma-separated state count bins (default: 2-5,6-10,11-15,16-20)")
    parser.add_argument("--cdf", default=None,
                        help="Output path for CDF chart (plan complexity distribution)")
    parser.add_argument("--combined", default=None,
                        help="Output path for combined chart (complexity + time, stacked)")
    args = parser.parse_args()

    bins = []
    for b in args.bins.split(","):
        lo, hi = b.strip().split("-")
        bins.append((int(lo), int(hi)))

    labels = args.labels or [Path(f).stem for f in args.files]
    if len(labels) != len(args.files):
        parser.error(f"Got {len(labels)} labels but {len(args.files)} files")

    configs = []
    for label, path in zip(labels, args.files):
        points = extract_verification_points(path)
        print(f"  {label}: {len(points)} verification calls from {Path(path).name}")
        configs.append((label, points))

    plot(configs, bins, args.output)
    if args.cdf:
        plot_cdf(configs, args.cdf)
    if args.combined:
        plot_combined(configs, args.combined)


if __name__ == "__main__":
    main()
