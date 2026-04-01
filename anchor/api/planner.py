"""Planner module — generates Anchor Plans from task descriptions via an LLM."""

from __future__ import annotations

import anchor
import json
import os
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List

import dspy
import z3

from anchor.utils.data_model_transformer import _extract_fields, _is_data_model, DatatypeTag
from anchor.utils.compile import ToolRegistry, PlanRegistry, compile_plans, parse_plans, type_to_str
from anchor.mcp.schemas import PlanDef, ToolDef
from anchor.plan.plan import Plan
from loguru import logger

DIR_PATH = Path(__file__).resolve().parent

# with open(os.path.join(DIR_PATH, "prompts", "expr_syntax_short.md")) as f:
#     EXPR_SYNTAX_PROMPT = f.read()
with open(os.path.join(DIR_PATH, "prompts", "plan_dsl_syntax.md")) as f:
    PLAN_FORMAT_PROMPT = f.read()


# ---------------------------------------------------------------------------
# Planner result
# ---------------------------------------------------------------------------

@dataclass
class PlannerResult:
    """Result of Planner.forward().

    Attributes
    ----------
    plan : Plan | None
        Compiled Anchor Plan, or None if an error occurred.
    plan_def : PlanDef | None
        Parsed PlanDef (available even when plan build fails).
    plan_str : str | None
        Raw plan string as produced by the LM (available even when parsing fails).
    error : str | None
        Human-readable error message, or None on success.
    """
    plan: dict[str, Plan] | None
    plan_def: dict[str, PlanDef] | None
    plan_str: str | None
    error: str | None

    @property
    def ok(self) -> bool:
        return self.plan is not None


# ---------------------------------------------------------------------------
# Planner signature and helpers
# ---------------------------------------------------------------------------

class _PlanSignature(dspy.Signature):
    """Generate a plan DSL program from a task description and available tools."""

    verifier_msg: str = dspy.InputField(
        desc="Error message from the verifier regarding the previous attempt. Empty on the first attempt."
    )
    history: dspy.History = dspy.InputField()
    plan_str: str = dspy.OutputField(
        desc=(
            "The plan DSL program written in the required format."
        )
    )
    response: str = dspy.OutputField(
        desc="Prose response or reasoning. Always fill this field."
    )


def _format_parse_error(exc: Exception, raw_plan: str) -> str:
    """Format a plan parsing error with source context for LLM feedback."""
    lines = raw_plan.splitlines()
    # Try to extract position from the error message
    msg = str(exc)
    # Add numbered source lines for reference
    numbered = "\n".join(f"  {i+1:3d} | {l}" for i, l in enumerate(lines))
    return (
        f"## Parse error\n{msg}\n\n"
        f"## Your plan source (with line numbers)\n{numbered}\n\n"
        f"## How to fix\n"
        f"- Check that every block uses correct syntax: `plan name {{ ... }}`, `inputs {{ ... }}`, `state_name {{ ... }}`\n"
        f"- Ensure all braces `{{` `}}` are balanced and properly nested\n"
        f"- Every variable declaration must be `name: type` (with a colon)\n"
        f"- Every transition arm must end with `goto state_label`\n"
        f"- Guard arrows use `=>` (not `->` or `=`)\n"
    )


def _format_compile_error(exc: Exception, raw_plan: str, category: str = "Compilation error") -> str:
    """Format a plan compilation error with source context for LLM feedback."""
    lines = raw_plan.splitlines()
    msg = str(exc)
    numbered = "\n".join(f"  {i+1:3d} | {l}" for i, l in enumerate(lines))
    return (
        f"## {category}\n{msg}\n\n"
        f"## Your plan source (with line numbers)\n{numbered}\n\n"
        f"## How to fix\n"
        f"- Read the error message carefully — it identifies the exact transition or expression that failed\n"
        f"- Check that all variable names match their declarations in `inputs` or `vars` blocks\n"
        f"- Check that all type names match the available types listed in the prompt\n"
        f"- Check that tool names match the available tools exactly (case-sensitive)\n"
        f"- Ensure field accessors (`.field`) use the correct field name for the datatype\n"
        f"- Ensure constructor calls (`Type.ctor(...)`) use the right constructor name and argument count\n"
    )


def _tool_defs_to_json(tool_defs: List[ToolDef]) -> str:
    """Serialise a ToolDef mapping to a compact JSON string for the planner prompt."""
    entries = []
    for td in tool_defs:
        entry: dict[str, Any] = {
            "name": td.name,
            "description": td.description,
            "parameters": [{"name": p.name, "type": type_to_str(p.type)} for p in td.parameters],
        }
        if td.contract_def is not None:
            cd = td.contract_def
            contract: dict[str, Any] = {
                "result_type": type_to_str(cd.result_type),
            }
            if cd.pre:
                contract["pre"] = cd.pre
            if cd.post:
                contract["post"] = cd.post
            entry["contract"] = str(contract)
        entries.append(entry)
    return json.dumps(entries, indent=2)



# ---------------------------------------------------------------------------
# Planner module
# ---------------------------------------------------------------------------

class Planner(dspy.Module):
    """DSPy module that generates an Anchor Plan from a task description.

    The LM is instructed with the Plan DSL reference
    (``PLAN_FORMAT_PROMPT``).  Its output is a DSL program string that is:

      1. Extracted into a ``PlanDef`` via :func:`parse_plan`.
      2. Compiled into an Anchor ``Plan`` via :func:`compile_plan`.

    Parameters
    ----------
    tool_registry : ToolRegistry
        Registry containing tool definitions and typing context.
    """

    def __init__(self, tool_registry: ToolRegistry, plan_registry: PlanRegistry, policy_desc: str | None = None, lm=None) -> None:
        super().__init__()
        self.tool_registry = tool_registry
        self.plan_registry = plan_registry
        self._tool_defs: List[ToolDef] = tool_registry.tool_defs
        self._typing_ctx: dict[str, z3.SortRef] = tool_registry.nominal_ctx
        self._py_typing_ctx: dict[str, type] = tool_registry.nominal_pyty_ctx
        self._policy_desc = policy_desc or "No policy provided."

        custom_data_models = {}
        for ty in tool_registry.typing_ctx.keys():
            if _is_data_model(ty):
                tname = type_to_str(ty)
                custom_data_models[tname] = ty
        avail_types = "; ".join(ty for ty in self._typing_ctx.keys())
        avail_tools = _tool_defs_to_json(tool_registry.tool_defs)
        data_models = "\n".join(f"{tname}: {ty.model_json_schema()}" for tname, ty in custom_data_models.items())

        z3_types = {}
        for ty in self._typing_ctx.values():
            if hasattr(ty, anchor.ANCHOR_DT_TAG):
                z3_types[ty.name()] = [(ty.constructor(i).name(),
                                           [f"{ty.accessor(i, j)}"
                                                for j in range(ty.constructor(i).arity())])
                                        for i in range(ty.num_constructors())]
        # (name, docstring)
        plan_docs = []
        for plan_name in self.plan_registry.plans():
            plan = self.plan_registry.get_plan(plan_name)
            if plan is not None:
                plan_docs.append(f"{plan_name}: {self.plan_registry.get_docstring(plan_name)}")

        self._predict = dspy.Predict(_PlanSignature, lm=lm)

        z3_types_str = "\n".join(f"  - {name}: {ctors}" for name, ctors in z3_types.items()) or "(none)"
        plan_docs_str = "\n".join(f"  - {doc}" for doc in plan_docs) or "(none)"
        data_models_str = data_models or "(none)"

        self._base_instructions = f"""\
You are a plan generator. Given a task description, produce a plan DSL program that follows the syntax and rules below exactly.

# Plan DSL Reference

{PLAN_FORMAT_PROMPT}

# Available Tools, Types, and Data Models

You must ONLY use the tools, types, and data models listed here. Do not invent new ones.

## Tools

Each tool has: name, description, parameters (with types), and an optional contract (result_type, pre/post conditions).

{avail_tools}

## Types

{avail_types}

## Custom Data Models

Format: <name>: <JSON schema>

{data_models_str}

## Data Model Constructors

Use these constructor names when calling `Type.ctor(...)`:

{z3_types_str}

## Reusable Sub-plans

These pre-defined plans can be invoked via `invoke`; you MUST use them as much as possible to avoid repetition:

{plan_docs_str}

# Policy

You MUST follow this policy when writing the plan:

{self._policy_desc}

# Rules for Fixing Errors

When fixing a verifier error:
- The fixed plan MUST still follow the policy above.
- Do NOT repeat the same mistake.
- Do NOT drop any input values from the user prompt.
- All `accepting` states MUST complete every operation the user requested."""
        self._predict.signature = self._predict.signature.with_instructions(self._base_instructions)
        self.prev_turns = dspy.History(messages=[])

    def set_task(self, task: str) -> None:
        """Set the task description in the system prompt.

        Call this once before the retry loop so the task is part of the
        system instructions rather than repeated in every user message.
        """
        self._predict.signature = self._predict.signature.with_instructions(
            self._base_instructions + f"\n\n## Task\n{task}"
        )

    def forward(
        self,
        verifier_msg: str
    ) -> PlannerResult:
        """Generate a plan for the current task.

        Parameters
        ----------
        verifier_msg : str
            Error feedback from the verifier on the previous attempt.
            Empty string on the first attempt.

        Returns
        -------
        PlannerResult
        """
        logger.info(f"[Planner] Generating plan")
        self.plan_registry.reset()
        pred = self._predict(
            verifier_msg=verifier_msg,
            history=self.prev_turns,
        )
        self.prev_turns.messages.append({
            "verifier_msg": verifier_msg,
            **pred
        })

        logger.info(f"[Planner] {pred.response}")

        def _drop_fence(raw):
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1]          # drop opening fence line
                raw = raw.rsplit("```", 1)[0].strip()  # drop closing fence
            return raw

        # Strip markdown fences the LM may add around the DSL program
        raw_plan_str = _drop_fence(pred.plan_str)

        logger.info(f"[Planner] Raw plan:\n{raw_plan_str}")

        try:
            plans = parse_plans(raw_plan_str)
        except (KeyError, TypeError, ValueError) as exc:
            return PlannerResult(
                plan=None, plan_def=None, plan_str=raw_plan_str,
                error=_format_parse_error(exc, raw_plan_str),
            )

        try:
            plans = compile_plans(plans, self.tool_registry, self.plan_registry)
            available_actions = set([t.name for t in self.tool_registry.defs.values()])
            for p in plans:
                # Preserve synthetic invoke actions (e.g. __invoke__subplan)
                # that compile_plan added for sub-plan invocations.
                invoke_actions = {t.action for t in plans[p].transitions if t.is_sub_plan}
                plans[p].actions = available_actions | invoke_actions
        except SyntaxError as exc:
            traceback.print_exc()
            return PlannerResult(
                plan=None, plan_def=plans, plan_str=raw_plan_str,
                error=_format_compile_error(exc, raw_plan_str, category="Expression syntax error"),
            )
        except (TypeError, ValueError) as exc:
            traceback.print_exc()
            return PlannerResult(
                plan=None, plan_def=plans, plan_str=raw_plan_str,
                error=_format_compile_error(exc, raw_plan_str, category="Plan compilation error"),
            )
        except Exception as exc:
            traceback.print_exc()
            return PlannerResult(
                plan=None, plan_def=plans, plan_str=raw_plan_str,
                error=_format_compile_error(exc, raw_plan_str, category="Unexpected build error"),
            )

        return PlannerResult(plan=plans, plan_def=plans, plan_str=raw_plan_str, error=None)
