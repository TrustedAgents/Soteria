#!/usr/bin/env python3
"""Standalone script to verify a single .plan file.

Usage:
    # With a benchmark setup module (provides tools + specs):
    python verify_plan.py plans/airline/modify_flight.plan --setup airline_setup
    python verify_plan.py plans/airline/modify_flight.plan --setup airline_setup --specs modification

    # Well-formedness only (no benchmark-specific tools/specs):
    python verify_plan.py my_plan.plan --no-setup

    # Options:
    python verify_plan.py plan.plan --setup my_setup --unrolling-bound 10 -v

Setup modules
-------------
A setup module is a Python file that exposes:

    def setup(tool_registry, plan_registry) -> dict:
        '''Register tools and load built-in sub-plans.
        Return {"specs": {name: callable, ...}} where each callable
        returns a list[Spec].'''

See ``airline_setup.py`` for an example.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
import loguru
from pathlib import Path
from typing import Any

from loguru import logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify a single .plan file",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("plan_file", type=str, help="Path to the .plan file")
    parser.add_argument(
        "--setup", type=str, default=None,
        help="Python module name (importable) that provides tools and specs setup",
    )
    parser.add_argument("--no-setup", action="store_true", help="Skip benchmark setup (well-formedness only)")
    parser.add_argument(
        "--specs", type=str, default="all",
        help="Which spec group to check (from the setup module), or 'none'",
    )
    parser.add_argument("--no-specs", action="store_true", help="Skip spec checking")
    parser.add_argument("--unrolling-bound", type=int, default=5, help="Loop unrolling bound (default: 5)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument(
        "--backend", type=str, default=None, choices=["z3", "dafny"],
        help="Verification backend (default: from settings.json, or 'dafny')",
    )
    args = parser.parse_args()

    from soteria.settings import resolve_verifier_backend
    args.backend = resolve_verifier_backend(args.backend)

    plan_path = Path(args.plan_file)
    if not plan_path.exists():
        print(f"Error: {plan_path} does not exist", file=sys.stderr)
        sys.exit(1)

    plan_str = plan_path.read_text()

    # --- Setup registries (import soteria first, then adjust logging) ----------
    from soteria.utils.compile import ToolRegistry, PlanRegistry
    from soteria.plan import Plan

    if not args.verbose:
        logger.remove()
        logger.add(sys.stderr, level="WARNING", format="<level>{level: <8}</level> | <level>{message}</level>")

    tool_registry = ToolRegistry()
    plan_registry = PlanRegistry()

    # Detect plan names in the target file so we can skip them when
    # loading built-in sub-plans (avoids "already registered" errors).
    import re
    target_plan_names = set(re.findall(r'^plan\s+(\w+)\s*\{', plan_str, re.MULTILINE))
    target_plan_names |= set(re.findall(r'^def\s+(\w+)\s*\(', plan_str, re.MULTILINE))

    spec_map: dict[str, Any] = {}

    if not args.no_setup:
        setup_name = args.setup
        # Auto-detect: if running from tau2-bench and no --setup given
        if setup_name is None:
            airline_setup_path = Path(__file__).parent / "airline_setup.py"
            if airline_setup_path.exists():
                setup_name = "airline_setup"

        if setup_name is not None:
            sys.path.insert(0, str(Path(__file__).parent))
            setup_mod = importlib.import_module(setup_name)
            setup_kwargs = {}
            # Pass skip_plans if the setup module supports it.
            import inspect
            if 'skip_plans' in inspect.signature(setup_mod.setup).parameters:
                setup_kwargs['skip_plans'] = target_plan_names
            result = setup_mod.setup(tool_registry, plan_registry, **setup_kwargs)
            spec_map = result.get("specs", {})

    # --- Load specs -----------------------------------------------------------
    specs: list = []
    if not args.no_specs and args.specs != "none" and spec_map:
        if args.specs in spec_map:
            specs = spec_map[args.specs]()
        elif args.specs != "all":
            print(f"Error: unknown spec group '{args.specs}'. Available: {list(spec_map.keys())}", file=sys.stderr)
            sys.exit(1)

    # --- Parse and compile ----------------------------------------------------
    print(f"Compiling {plan_path.name} ...")
    t0 = time.time()
    try:
        plans = Plan.parse_from(plan_str, tool_registry, plan_registry)
    except Exception as exc:
        print(f"\nCOMPILATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"  Compiled {len(plans)} plan(s) in {time.time() - t0:.2f}s: {list(plans.keys())}")
    if specs:
        print(f"  Loaded {len(specs)} specs ({args.specs})")

    # --- Verify ----------------------------------------------------------------
    from soteria.verify.verifier import verify_plan
    from soteria.utils.exceptions import VerificationError

    all_ok = True
    for plan_name, plan in plans.items():
        print(f"\nVerifying '{plan_name}' ...")
        t0 = time.time()
        try:
            verify_plan(
                plan,
                specs=specs,
                backend=args.backend,
                tool_registry=tool_registry,
                unrolling_bound=args.unrolling_bound,
            )
            print(f"  PASSED ({time.time() - t0:.2f}s)")
        except VerificationError as exc:
            print(f"  FAILED [{exc.spec}]: {exc.message}")
            if exc.fix:
                print(f"  Fix: {exc.fix}")
            all_ok = False
        except Exception as exc:
            print(f"  ERROR: {exc}")
            all_ok = False
        finally:
            from soteria.utils.compile import reset_solver
            reset_solver()

    print()
    if all_ok:
        print("ALL CHECKS PASSED")
    else:
        print("SOME CHECKS FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
