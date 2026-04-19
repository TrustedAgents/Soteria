"""Setup module for the tau2-bench retail benchmark.

Used by ``verify_plan.py`` to register tools, load built-in sub-plans,
and provide spec groups.
"""
from __future__ import annotations

from pathlib import Path
from loguru import logger

from soteria.utils.compile import ToolRegistry, PlanRegistry
from soteria.plan import Plan


def setup(tool_registry: ToolRegistry, plan_registry: PlanRegistry, skip_plans: set[str] | None = None) -> dict:
    """Register retail tools and built-in sub-plans.

    Returns ``{"specs": {name: callable, ...}}`` where each callable
    returns a ``list[Spec]``.
    """
    from retail_tools import setup_retail_tools
    from soteria.utils.compile import protect_map_registry
    setup_retail_tools(tool_registry)

    # Load built-in sub-plans
    plans_dir = Path(__file__).parent / "plans" / "retail"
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
    # Protect the map UFs registered while compiling built-in sub-plans so
    # they survive reset_map_registry() between planner retries / tasks.
    protect_map_registry()

    from retail_specs import (
        all_specs, authentication_specs, order_check_specs,
        cancellation_specs, modification_specs, return_specs,
        exchange_specs, product_verification_specs,
        user_verification_specs, safety_specs,
    )
    return {
        "specs": {
            "all": all_specs,
            "authentication": authentication_specs,
            "order_check": order_check_specs,
            "cancellation": cancellation_specs,
            "modification": modification_specs,
            "return": return_specs,
            "exchange": exchange_specs,
            "product_verification": product_verification_specs,
            "user_verification": user_verification_specs,
            "safety": safety_specs,
        },
    }
