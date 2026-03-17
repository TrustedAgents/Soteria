"""
Session state management for the Anchor MCP server.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import z3

from anchor.utils.compile import ToolRegistry
from anchor.plan.plan import Plan
from anchor.plan.transition import ActionContract
from anchor.system import PGAS, SystemConfig

from .schemas import (
    DatatypeDef,
    InterventionRule,
    SpecDef,
    ToolDef,
    VarDef,
    VerificationResult,
)


@dataclass
class SessionState:
    """Mutable session state persisting across MCP tool calls."""

    # Phase 1: Setup
    policy_docs: dict[str, str] = field(default_factory=dict)
    specs: list[SpecDef] = field(default_factory=list)
    tools: dict[str, ToolDef] = field(default_factory=dict)
    contracts: dict[str, ActionContract] = field(default_factory=dict)
    intervention_rules: list[InterventionRule] = field(default_factory=list)
    variables: dict[str, VarDef] = field(default_factory=dict)
    # Custom Z3 datatype sorts, keyed by their registered type-name string.
    # Used by plan_builder and expr_parser when resolving type annotations that
    # reference user-defined datatypes (e.g. "GiftCard", "Order").
    custom_sorts: dict[str, z3.SortRef] = field(default_factory=dict)
    datatypes: dict[str, DatatypeDef] = field(default_factory=dict)

    # Phase 2: Planning
    plan: Plan | None = None
    plan_json: dict | None = None  # raw JSON from the submitted plan, for debugging
    verification: VerificationResult | None = None
    plan_approved: bool = False

    # Phase 3: Execution
    pgas: PGAS | None = None
    config: SystemConfig | None = None
    registry: ToolRegistry = field(default_factory=ToolRegistry)

    def reset_plan(self) -> None:
        """Reset plan-related state (when submitting a new plan)."""
        self.plan = None
        self.verification = None
        self.plan_approved = False
        self.pgas = None
        self.config = None

    def reset_execution(self) -> None:
        """Reset execution state (when restarting execution)."""
        self.pgas = None
        self.config = None
