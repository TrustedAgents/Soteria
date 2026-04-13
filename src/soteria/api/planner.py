"""Planner module — generates Anchor Plans from task descriptions via an LLM."""

from __future__ import annotations

import soteria
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List

import dspy
import z3

from soteria.utils.data_model_transformer import _extract_fields, _is_data_model, DatatypeTag
from soteria.utils.compile import ToolRegistry, PlanRegistry, compile_plans, parse_plans, type_to_str
from soteria.utils.plan_serializer import json_to_plan_defs, plandef_to_dsl
from soteria.utils.schemas import PlanDef, ToolDef
from soteria.plan.plan import Plan
from loguru import logger

DIR_PATH = Path(__file__).resolve().parent

with open(os.path.join(DIR_PATH, "prompts", "plan_json_format.md")) as f:
    PLAN_FORMAT_PROMPT = f.read()

_COMMON_MISTAKES_PATH = os.path.join(DIR_PATH, "prompts", "common_mistakes.md")
if os.path.isfile(_COMMON_MISTAKES_PATH):
    with open(_COMMON_MISTAKES_PATH) as f:
        COMMON_MISTAKES_PROMPT = f.read()
else:
    COMMON_MISTAKES_PROMPT = ""

# Maximum number of prior exchanges kept in planner history.
# Each exchange adds ~13K tokens; capping at 1 prevents quadratic growth
# while still giving the LLM its most recent attempt for context.
_MAX_HISTORY_ENTRIES = 1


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
    """Generate a plan as a structured JSON object from a task description and available tools."""

    verifier_msg: str = dspy.InputField(
        desc="Error message from the verifier regarding the previous attempt. Empty on the first attempt."
    )
    history: dspy.History = dspy.InputField()
    plan_json: str = dspy.OutputField(
        desc=(
            "A JSON string representing the plan(s). Must be valid JSON matching the schema in the instructions. "
            "Expression strings in 'guard', 'update', 'requires', 'ensures', and 'llm_eval_def.ensures' "
            "must follow the DSL expression syntax described in the instructions. "
            "Do NOT wrap in markdown fences."
        )
    )
    response: str = dspy.OutputField(
        desc="Prose response or reasoning. Always fill this field."
    )


def _format_json_error(exc: Exception, raw: str) -> str:
    """Format a JSON parsing error for LLM feedback."""
    return (
        f"JSON parse error: {exc}\n"
        f"Fix: output valid JSON matching the schema in the instructions. "
        f"Check for: missing commas, unquoted keys, trailing commas, single quotes instead of double quotes."
    )


def _format_parse_error(exc: Exception, raw_plan: str) -> str:
    """Format a plan DSL parsing error for LLM feedback."""
    return f"DSL parse error after serialization: {exc}"


def _format_compile_error(exc: Exception, raw_plan: str, category: str = "Compilation error") -> str:
    """Format a plan compilation error for LLM feedback."""
    return f"{category}: {exc}"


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
            if hasattr(ty, soteria.ANCHOR_DT_TAG):
                z3_types[ty.name()] = [(ty.constructor(i).name(),
                                           [f"{ty.accessor(i, j)}"
                                                for j in range(ty.constructor(i).arity())])
                                        for i in range(ty.num_constructors())]
        # (name, docstring)
        plan_docs = []
        plan_examples = []
        for plan_name in self.plan_registry.plans():
            plan = self.plan_registry.get_plan(plan_name)
            if plan is not None:
                plan_docs.append(f"{plan_name}: {self.plan_registry.get_docstring(plan_name)}")
                dsl_src = self.plan_registry.get_dsl_source(plan_name)
                if dsl_src and len(plan_examples) < 3:
                    plan_examples.append((plan_name, dsl_src))

        self._predict = dspy.Predict(_PlanSignature, lm=lm)

        z3_types_str = "\n".join(f"  - {name}: {ctors}" for name, ctors in z3_types.items()) or "(none)"
        plan_docs_str = "\n".join(f"  - {doc}" for doc in plan_docs) or "(none)"
        if plan_examples:
            examples_parts = []
            for name, src in plan_examples:
                examples_parts.append(f"### Example: {name}\n```\n{src.strip()}\n```")
            examples_section = (
                "## Verified Plan Examples\n\n"
                "These are verified sub-plans from this domain. Study them to understand "
                "the correct DSL patterns, guard structure, and tool call conventions. "
                "Follow the same style.\n\n"
                + "\n\n".join(examples_parts)
            )
        else:
            examples_section = ""
        data_models_str = data_models or "(none)"

        self._base_instructions = f"""\
You are a plan generator. Given a task description, produce a plan as a JSON object following the schema below exactly.

# Plan JSON Format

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

These pre-defined plans can be invoked via `invoke`.
When verifier struggles to verify or you struggle to get a plan verified, consider invoking these sub-plans to accomplish common tasks.
You MUST use them as much as possible to avoid repetition:

{plan_docs_str}

{examples_section}

# Common Mistakes

Avoid these — they cause the majority of verification failures:

{COMMON_MISTAKES_PROMPT}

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
        self._task_instructions = self._base_instructions + f"\n\n## Task\n{task}"
        self._predict.signature = self._predict.signature.with_instructions(
            self._task_instructions
        )

    def _retry_instructions(self) -> str:
        """Build focused system instructions for a retry attempt.

        Adds a short preamble directing the model to prioritize the error
        (passed separately via the ``verifier_msg`` input field) over the
        reference material.  Does NOT duplicate the error itself — it
        appears exactly once, in the input field.
        """
        base = getattr(self, "_task_instructions", self._base_instructions)
        return (
            "## YOUR ONLY JOB RIGHT NOW: FIX THE ERROR DESCRIBED BELOW\n\n"
            "The error message in the input describes exactly what went wrong.\n"
            "Read it carefully. Change ONLY what the error describes.\n"
            "Do not restructure the plan. Do not change correct parts.\n"
            "---\n\n"
        ) + base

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

        # On retries, inject the error at the top of the instructions so it
        # gets model attention before the 800-line DSL reference.
        if verifier_msg:
            predict = self._predict.deepcopy()
            predict.signature = predict.signature.with_instructions(
                self._retry_instructions()
            )
        else:
            predict = self._predict

        pred = predict(
            verifier_msg=verifier_msg,
            history=self.prev_turns,
        )
        # Store a compact history entry on retries only (first attempt has
        # nothing useful to record).  We store just the LLM's prose response —
        # the error message and plan JSON are already available in verifier_msg
        # on the next call, so duplicating them here wastes tokens.
        if verifier_msg:
            # Truncate the error to a short summary — the full error is in
            # the verifier_msg input field, not in history.
            error_summary = verifier_msg[:300] + ("..." if len(verifier_msg) > 300 else "")
            self.prev_turns.messages.append({
                "prior_error_summary": error_summary,
                "response": pred.response,
            })
            # Cap history to prevent quadratic context growth.
            # Use in-place deletion since dspy.History is a frozen Pydantic model
            # (attribute reassignment raises ValidationError).
            while len(self.prev_turns.messages) > _MAX_HISTORY_ENTRIES:
                del self.prev_turns.messages[0]

        logger.info(f"[Planner] {pred.response}")

        raw_json_str = pred.plan_json.strip()
        logger.info(f"[Planner] Raw plan JSON:\n{raw_json_str}")

        # Step 1: Parse JSON → dict[str, PlanDef]
        try:
            plan_defs = json_to_plan_defs(raw_json_str)
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            return PlannerResult(
                plan=None, plan_def=None, plan_str=raw_json_str,
                error=_format_json_error(exc, raw_json_str),
            )

        # Step 2: Pre-validate expression strings before compilation
        from soteria.utils.compile import validate_plan_expressions
        expr_errors: list[str] = []
        for pdef in plan_defs.values():
            expr_errors.extend(validate_plan_expressions(pdef, self.tool_registry, self.plan_registry))
        if expr_errors:
            dsl_text_for_log = "(serialization skipped due to expression errors)"
            error_msg = (
                "Expression errors in plan:\n"
                + "\n".join(f"  - {e}" for e in expr_errors)
            )
            return PlannerResult(
                plan=None, plan_def=plan_defs, plan_str=dsl_text_for_log,
                error=error_msg,
            )

        # Step 3: Serialize PlanDef → DSL text (deterministic)
        try:
            dsl_text = plandef_to_dsl(plan_defs)
        except Exception as exc:
            return PlannerResult(
                plan=None, plan_def=plan_defs, plan_str=None,
                error=f"Internal serialization error: {exc}",
            )

        logger.info(f"[Planner] Serialized DSL:\n{dsl_text}")

        # Step 4: Re-parse DSL text → PlanDef (validates the serializer output)
        try:
            plans = parse_plans(dsl_text)
        except (KeyError, TypeError, ValueError) as exc:
            return PlannerResult(
                plan=None, plan_def=plan_defs, plan_str=dsl_text,
                error=_format_parse_error(exc, dsl_text),
            )

        # Step 5: Compile (existing pipeline, unchanged)
        try:
            plans = compile_plans(plans, self.tool_registry, self.plan_registry)
            available_actions = set([t.name for t in self.tool_registry.defs.values()])
            for p in plans:
                invoke_actions = {t.action for t in plans[p].transitions if t.is_sub_plan}
                plans[p].actions = available_actions | invoke_actions
        except SyntaxError as exc:
            return PlannerResult(
                plan=None, plan_def=plans, plan_str=dsl_text,
                error=_format_compile_error(exc, dsl_text, category="Expression syntax error"),
            )
        except (TypeError, ValueError) as exc:
            return PlannerResult(
                plan=None, plan_def=plans, plan_str=dsl_text,
                error=_format_compile_error(exc, dsl_text, category="Plan compilation error"),
            )
        except Exception as exc:
            return PlannerResult(
                plan=None, plan_def=plans, plan_str=dsl_text,
                error=_format_compile_error(exc, dsl_text, category="Unexpected build error"),
            )

        return PlannerResult(plan=plans, plan_def=plans, plan_str=dsl_text, error=None)
