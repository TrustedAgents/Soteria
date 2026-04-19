"""Task Decomposer — produces a Blueprint for the Planner.

Decomposes a complex task into an ordered list of sub-goals, deciding
which registered sub-plans to reuse and which need fresh plan logic.
The Planner then translates the blueprint into DSL code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, List

import dspy

from soteria.utils.compile import ToolRegistry, PlanRegistry
from soteria.api.planner import _tool_defs_to_json
from loguru import logger


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SubGoal:
    """A single step in the blueprint.

    Attributes
    ----------
    description : str
        Natural-language description of what this step accomplishes.
    strategy : str
        ``"reuse"`` to invoke one or more registered sub-plans,
        ``"fresh"`` to have the planner write new plan logic.
    sub_plan_names : list[str]
        Names of the registered sub-plans to invoke (when ``strategy ==
        "reuse"``).  Multiple plans are composed sequentially within the
        step.  Empty when ``strategy == "fresh"``.
    details : str
        Extra context for the planner: argument mapping hints, guard
        conditions, which tools to use, error handling, etc.
    """
    description: str
    strategy: str
    sub_plan_names: list[str] = field(default_factory=list)
    details: str = ""


@dataclass
class Blueprint:
    """Semi-structured plan skeleton produced by the Decomposer.

    The planner receives this as structured guidance so it only needs to
    focus on DSL translation rather than task reasoning.
    """
    task_summary: str
    sub_goals: list[SubGoal]
    reasoning: str = ""


@dataclass
class DecomposerResult:
    """Result of a decomposition attempt."""
    blueprint: Blueprint | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.blueprint is not None


# ---------------------------------------------------------------------------
# DSPy signature
# ---------------------------------------------------------------------------

class _DecomposeSignature(dspy.Signature):
    """Decompose a task into an ordered list of sub-goals, deciding which
    registered sub-plans to reuse and which need fresh plan logic."""

    task: str = dspy.InputField(desc="Task description from the user.")
    policy: str = dspy.InputField(desc="Policy document the plan must follow.")
    available_sub_plans: str = dspy.InputField(
        desc="Catalog of reusable sub-plans with name and docstring."
    )
    available_tools: str = dspy.InputField(
        desc="Tool definitions with parameter types and contracts."
    )
    feedback: str = dspy.InputField(
        desc="Error from a previous decomposition attempt, or empty."
    )
    history: dspy.History = dspy.InputField()
    blueprint_json: dict = dspy.OutputField(
        desc=(
            'JSON object with keys: "task_summary" (string), '
            '"sub_goals" (list of {description, strategy, sub_plan_names, details}), '
            '"reasoning" (string). '
            'strategy must be "reuse" or "fresh". '
            'sub_plan_names is a list of plan names when strategy is "reuse" (can be multiple), '
            'empty list when "fresh".'
        )
    )


# ---------------------------------------------------------------------------
# Decomposer module
# ---------------------------------------------------------------------------

class Decomposer(dspy.Module):
    """Decomposes a task into a :class:`Blueprint` for the Planner.

    Parameters
    ----------
    tool_registry : ToolRegistry
        Registry of available tools.
    plan_registry : PlanRegistry
        Registry of reusable sub-plans.
    policy_desc : str | None
        Policy document text.
    lm : dspy.LM | None
        Language model for decomposition.
    """

    # Maximum conversation turns to retain (prevents quadratic context growth)
    _MAX_HISTORY: int = 2

    def __init__(
        self,
        tool_registry: ToolRegistry,
        plan_registry: PlanRegistry,
        policy_desc: str | None = None,
        lm: dspy.LM | None = None,
    ) -> None:
        super().__init__()
        self.plan_registry = plan_registry

        # Build sub-plan catalog (name + docstring)
        plan_docs: list[str] = []
        for plan_name in plan_registry.plans():
            docstring = plan_registry.get_docstring(plan_name)
            plan_docs.append(f"### {plan_name}\n{docstring}")
        sub_plans_str = "\n\n".join(plan_docs) if plan_docs else "(none)"

        # Build tool summaries
        avail_tools = _tool_defs_to_json(tool_registry.tool_defs)

        policy_str = policy_desc or "No policy provided."

        instructions = f"""\
You are a task decomposer. Given a task, break it into an ordered list of sub-goals.

For each sub-goal, decide whether to REUSE existing sub-plans or mark it as FRESH (needs new logic).

## Rules
- MAXIMIZE reuse of existing sub-plans. Every sub-goal that can be accomplished by an existing sub-plan MUST use strategy "reuse". Only use "fresh" when no existing sub-plan covers the sub-goal.
- A single sub-goal may compose MULTIPLE sub-plans sequentially (list all of them in sub_plan_names). For example, if the task requires cancelling a flight and then issuing compensation, a sub-goal can reuse both "cancel_flight" and "compensation".
- When reusing, specify sub_plan_names as a list of plan names exactly as listed below.
- In the details field, describe how to map task inputs to sub-plan inputs, what to do on success/failure, and any guard conditions between composed sub-plans.
- For fresh sub-goals, describe which tools to use and what guards/checks are needed.
- Follow the policy strictly when deciding task structure and guards.

## Available Sub-plans

{sub_plans_str}

## Available Tools

{avail_tools}

## Policy

{policy_str}"""

        self._predict = dspy.Predict(_DecomposeSignature, lm=lm)
        self._predict.signature = self._predict.signature.with_instructions(instructions)
        self.prev_turns = dspy.History(messages=[])

    def forward(self, task: str, feedback: str = "") -> DecomposerResult:
        """Decompose *task* into a Blueprint.

        Parameters
        ----------
        task : str
            The task description.
        feedback : str
            Error feedback from a previous attempt.

        Returns
        -------
        DecomposerResult
        """
        logger.info("[Decomposer] Generating blueprint")
        try:
            pred = self._predict(
                task=task,
                policy="(see system instructions)",
                available_sub_plans="(see system instructions)",
                available_tools="(see system instructions)",
                feedback=feedback,
                history=self.prev_turns,
            )
        except Exception as exc:
            return DecomposerResult(blueprint=None, error=f"LLM call failed: {exc}")

        self.prev_turns.messages.append({
            "feedback": feedback,
            **pred,
        })
        # Cap history to prevent quadratic context growth (matches planner behavior)
        while len(self.prev_turns.messages) > self._MAX_HISTORY:
            del self.prev_turns.messages[0]

        try:
            raw = pred.blueprint_json
            blueprint = self._parse_blueprint(raw)
        except (KeyError, TypeError, ValueError) as exc:
            return DecomposerResult(blueprint=None, error=f"Blueprint parse error: {exc}")

        # Validate sub-plan references
        for sg in blueprint.sub_goals:
            if sg.strategy == "reuse":
                for name in sg.sub_plan_names:
                    if not self.plan_registry.has(name):
                        available = self.plan_registry.plans()
                        return DecomposerResult(
                            blueprint=None,
                            error=(
                                f"Sub-goal references unknown sub-plan '{name}'. "
                                f"Available sub-plans: {available}"
                            ),
                        )

        logger.info(
            f"[Decomposer] Blueprint: {blueprint.task_summary} "
            f"({len(blueprint.sub_goals)} sub-goals)"
        )
        return DecomposerResult(blueprint=blueprint)

    @staticmethod
    def _parse_blueprint(raw: dict) -> Blueprint:
        """Parse a raw dict into a Blueprint."""
        task_summary = raw.get("task_summary", "")
        reasoning = raw.get("reasoning", "")
        raw_goals = raw.get("sub_goals", [])
        if not isinstance(raw_goals, list):
            raise ValueError(f"sub_goals must be a list, got {type(raw_goals).__name__}")

        sub_goals: list[SubGoal] = []
        for i, sg in enumerate(raw_goals):
            if not isinstance(sg, dict):
                raise ValueError(f"sub_goals[{i}] must be a dict, got {type(sg).__name__}")
            strategy = sg.get("strategy", "fresh")
            if strategy not in ("reuse", "fresh"):
                raise ValueError(
                    f"sub_goals[{i}].strategy must be 'reuse' or 'fresh', got '{strategy}'"
                )
            # Accept both "sub_plan_names" (list) and legacy "sub_plan_name" (string)
            names = sg.get("sub_plan_names", [])
            if isinstance(names, str):
                names = [names] if names else []
            legacy_name = sg.get("sub_plan_name")
            if legacy_name and not names:
                names = [legacy_name] if isinstance(legacy_name, str) else legacy_name
            sub_goals.append(SubGoal(
                description=sg.get("description", ""),
                strategy=strategy,
                sub_plan_names=names,
                details=sg.get("details", ""),
            ))

        return Blueprint(
            task_summary=task_summary,
            sub_goals=sub_goals,
            reasoning=reasoning,
        )


# ---------------------------------------------------------------------------
# Blueprint formatting for the planner
# ---------------------------------------------------------------------------

def format_for_planner(blueprint: Blueprint) -> str:
    """Format a Blueprint as markdown for the Planner's task prompt.

    The output is structured natural language — no DSL syntax. The planner
    translates this into plan DSL code.
    """
    lines: list[str] = []
    lines.append("## Blueprint (follow this structure closely)")
    lines.append("")
    lines.append(f"Task: {blueprint.task_summary}")
    lines.append("")

    for i, sg in enumerate(blueprint.sub_goals, 1):
        if sg.strategy == "reuse" and sg.sub_plan_names:
            names = ", ".join(sg.sub_plan_names)
            header = f"### Step {i} (REUSE: {names})"
        else:
            header = f"### Step {i} (FRESH — write new plan logic)"
        lines.append(header)
        lines.append(sg.description)
        if sg.details:
            lines.append(sg.details)
        lines.append("")

    if blueprint.reasoning:
        lines.append(f"### Reasoning")
        lines.append(blueprint.reasoning)
        lines.append("")

    return "\n".join(lines)
