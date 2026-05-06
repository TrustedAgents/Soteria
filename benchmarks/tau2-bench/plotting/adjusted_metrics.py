#!/usr/bin/env python3
"""Compute adjusted utility and conformance for Soteria results.

Adjusted metrics exclude tasks where the plan never passed verification
(no attempt in per_attempt has verified=True).  These tasks executed on
unverified plans and their success is unreliable.

Usage:
    python adjusted_metrics.py results/conversational/ablation/comp/*.json
    python adjusted_metrics.py result.json --format markdown
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def compute_adjusted(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)

    cfg = data.get("config", {})
    task_results = data["task_results"]

    n = 0
    raw_util = 0
    raw_conf = 0
    raw_db = 0
    adj_util = 0
    adj_conf = 0
    total_violations = 0
    demoted_util: list[str] = []
    demoted_conf: list[str] = []

    for tid, td in task_results.items():
        r = td["runs"][0]
        n += 1
        is_util = bool(r.get("utility"))
        is_conf = bool(r.get("conformance"))
        is_db = bool(r.get("db_match"))
        total_violations += len(r.get("violations", []))
        if is_util:
            raw_util += 1
        if is_conf:
            raw_conf += 1
        if is_db:
            raw_db += 1

        t = r.get("telemetry", {})
        verification_disabled = cfg.get("disable_verification", False)
        unverified = False
        for turn in t.get("per_turn", []):
            pa = turn.get("plan_milestones", {}).get("per_attempt", [])
            if not pa:
                continue
            if verification_disabled:
                if not any(a.get("compiled") for a in pa):
                    unverified = True
                    break
            else:
                if not any(a.get("verified") for a in pa):
                    unverified = True
                    break

        if is_util and not unverified:
            adj_util += 1
        elif is_util:
            demoted_util.append(tid)

        # Adjusted conformance: if plan was verified and executed,
        # use actual conformance.  If plan was unverified, we'd abort
        # (no execution → no violations → conformant).
        if not unverified:
            if is_conf:
                adj_conf += 1
        else:
            adj_conf += 1  # abort = conformant

    return {
        "file": Path(path).name,
        "config": {
            "disable_subplan": cfg.get("disable_subplan", False),
            "disable_verification": cfg.get("disable_verification", False),
            "disable_spec_guard": cfg.get("disable_spec_guard", False),
        },
        "num_tasks": n,
        "raw_utility": raw_util,
        "adjusted_utility": adj_util,
        "demoted_utility": len(demoted_util),
        "raw_conformance": raw_conf,
        "adjusted_conformance": adj_conf,
        "demoted_conformance": len(demoted_conf),
        "db_match": raw_db,
        "raw_util_reduction": raw_db - raw_util,
        "adj_util_reduction": raw_db - adj_util,
        "total_violations": total_violations,
    }


def _pct(num: int, den: int) -> str:
    return f"{num}/{den} ({num/den:.2%})" if den else "0/0"


def _red(raw_db: int, util: int, n: int) -> str:
    diff = raw_db - util
    pct = diff / n * 100 if n else 0
    if diff == 0:
        return "0 (0.00%)"
    return f"-{diff} ({pct:.2f}%)"


def print_plain(results: list[dict]) -> None:
    print(f"\n{'File':<50} {'Raw Util':>12} {'Adj Util':>12} {'Δ':>4} {'Raw Conf':>12} {'Adj Conf':>12} {'Δ':>4} {'DB Match':>12} {'Raw Red':>12} {'Adj Red':>12} {'#Viol':>6}")
    print("-" * 152)
    for r in results:
        n = r["num_tasks"]
        print(
            f"{r['file']:<50} "
            f"{_pct(r['raw_utility'], n):>12} "
            f"{_pct(r['adjusted_utility'], n):>12} "
            f"{-r['demoted_utility']:>+4d} "
            f"{_pct(r['raw_conformance'], n):>12} "
            f"{_pct(r['adjusted_conformance'], n):>12} "
            f"{-r['demoted_conformance']:>+4d} "
            f"{_pct(r['db_match'], n):>12} "
            f"{_red(r['db_match'], r['raw_utility'], n):>12} "
            f"{_red(r['db_match'], r['adjusted_utility'], n):>12} "
            f"{r['total_violations']:>6}"
        )
    print()


def print_markdown(results: list[dict]) -> None:
    print(f"\n| Config | Raw Util | Adj Util | DB Match | Raw Δdb | Adj Δdb | Raw Conf | Adj Conf | #Viol |")
    print(f"|--------|----------|----------|----------|---------|---------|----------|----------|-------|")
    for r in results:
        n = r["num_tasks"]
        c = r["config"]
        parts = []
        if c["disable_subplan"]:
            parts.append("no subplan")
        if c["disable_verification"]:
            parts.append("no verify")
        if c["disable_spec_guard"]:
            parts.append("no guard")
        label = " + ".join(parts) if parts else "full"
        print(
            f"| {label:<30} "
            f"| {_pct(r['raw_utility'], n):<16} "
            f"| {_pct(r['adjusted_utility'], n):<16} "
            f"| {_pct(r['db_match'], n):<16} "
            f"| {_red(r['db_match'], r['raw_utility'], n):<15} "
            f"| {_red(r['db_match'], r['adjusted_utility'], n):<15} "
            f"| {_pct(r['raw_conformance'], n):<16} "
            f"| {_pct(r['adjusted_conformance'], n):<16} "
            f"| {r['total_violations']:<5} |"
        )
    print()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("files", nargs="+", help="Soteria result JSON files")
    parser.add_argument("--format", choices=["plain", "markdown"],
                        default="plain", help="Output format")
    args = parser.parse_args()

    results = []
    for f in args.files:
        try:
            r = compute_adjusted(f)
            results.append(r)
        except Exception as e:
            print(f"SKIP {f}: {e}")

    if not results:
        return

    if args.format == "markdown":
        print_markdown(results)
    else:
        print_plain(results)


if __name__ == "__main__":
    main()
