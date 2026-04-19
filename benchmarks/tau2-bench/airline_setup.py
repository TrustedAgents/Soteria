"""Setup module for the tau2-bench airline benchmark.

Used by ``verify_plan.py`` to register tools, load built-in sub-plans,
and provide spec groups.
"""
from __future__ import annotations

from pathlib import Path
from loguru import logger

from soteria.utils.compile import ToolRegistry, PlanRegistry
from soteria.plan import Plan


def setup(tool_registry: ToolRegistry, plan_registry: PlanRegistry, skip_plans: set[str] | None = None) -> dict:
    """Register airline tools and built-in sub-plans.

    Returns ``{"specs": {name: callable, ...}}`` where each callable
    returns a ``list[Spec]``.
    """
    from tools import setup_airline_tools
    from soteria.utils.compile import protect_map_registry
    setup_airline_tools(tool_registry)

    # Load built-in sub-plans
    plans_dir = Path(__file__).parent / "plans" / "airline"
    skip = skip_plans or set()
    if plans_dir.exists():
        for fname in sorted(plans_dir.iterdir()):
            if fname.suffix == ".plan" and fname.stem not in skip:
                try:
                    Plan.parse_from(fname.read_text(), tool_registry, plan_registry, is_builtin=True)
                    docstring_path = fname.with_suffix(".docstring")
                    if docstring_path.exists():
                        plan_registry.set_docstring(fname.stem, docstring_path.read_text())
                except Exception:
                    logger.opt(exception=True).warning(f"Failed to parse built-in plan {fname.stem}")
    # Protect the __map_N UFs registered during built-in compilation so
    # they survive reset_map_registry() between planner retries / tasks.
    protect_map_registry()

    from airline_specs import (
        all_specs, cancellation_specs, modification_specs, booking_specs,
        compensation_specs, safety_specs, verification_specs, relational_specs,
    )
    return {
        "specs": {
            "all": all_specs,
            "cancellation": cancellation_specs,
            "modification": modification_specs,
            "booking": booking_specs,
            "compensation": compensation_specs,
            "safety": safety_specs,
            "verification": verification_specs,
            "relational": relational_specs,
        },
    }
