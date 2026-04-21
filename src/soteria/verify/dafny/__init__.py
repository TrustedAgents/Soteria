"""Dafny verification backend for Soteria.

Public API
----------
``emit_dafny(plan, specs)`` — generate a .dfy file encoding the plan.
``verify_plan_dafny(plan, specs)`` — generate + run ``dafny verify``.
``VerificationBackend`` — enum for selecting Z3 vs Dafny backend.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from loguru import logger

from soteria.plan import Plan
from soteria.verify.dafny.emitter import emit_dafny
from soteria.verify.dafny.driver import run_dafny_verify, DafnyResult, VerificationError


class VerificationBackend(Enum):
    Z3 = "z3"
    DAFNY = "dafny"


def verify_plan_dafny(
    plan: Plan,
    specs: Optional[list] = None,
    timeout_sec: int = 120,
    dafny_path: str | None = None,
    extra_args: list[str] | None = None,
    *,
    tool_registry=None,
    pre_called_context: dict | None = None,
    pre_call_var_map: dict | None = None,
) -> DafnyResult:
    """Generate Dafny code from *plan* and run ``dafny verify``.

    This is the main entry point for the Dafny backend.  It combines
    emission (:func:`emit_dafny`) and verification (:func:`run_dafny_verify`)
    in a single call.

    Dafny executable path and extra arguments are resolved in order:
    1. Explicit ``dafny_path`` / ``extra_args`` parameters.
    2. ``dafny_config`` section in ``.soteria/settings.json``.
    3. Defaults (``"dafny"`` on PATH, no extra args).

    Parameters
    ----------
    plan : Plan
        A compiled, analyzed plan.
    specs : list[Spec] | None
        Safety specifications to assert at accepting states.
    timeout_sec : int
        Subprocess timeout for the Dafny invocation.
    dafny_path : str | None
        Override for the Dafny executable path.
    extra_args : list[str] | None
        Override for extra Dafny CLI arguments.
    tool_registry : ToolRegistry | None
        Used to derive contracts for spec-referenced actions absent
        from the plan.
    pre_called_context : dict | None
        Map of variable name → ContextEntry for pre-called actions.
        These are injected as assumed call records in the ghost state.

    Returns
    -------
    DafnyResult
        Structured result with pass/fail, errors, and raw output.
    """
    logger.info("[Dafny] Emitting Dafny code...")
    dfy_source = emit_dafny(
        plan, specs,
        tool_registry=tool_registry,
        pre_called_context=pre_called_context,
        pre_call_var_map=pre_call_var_map,
    )
    logger.info(f"[Dafny] Generated {len(dfy_source)} chars of Dafny code.")

    logger.info("[Dafny] Running dafny verify...")
    result = run_dafny_verify(
        dfy_source,
        timeout_sec=timeout_sec,
        dafny_path=dafny_path,
        extra_args=extra_args,
    )

    if result.passed:
        logger.success("[Dafny] Verification passed.")
    else:
        for err in result.errors:
            logger.error(f"[Dafny] {err.spec}: {err.msg}")

    return result
