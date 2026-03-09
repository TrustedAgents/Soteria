"""Planner module — generates Anchor Plans from task descriptions via an LLM."""

from __future__ import annotations

import json
import os
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List

import dspy
import z3

from anchor.api.data_model_transformer import _extract_fields, _is_data_model
from anchor.api.utils import compile_plan, type_to_str
from anchor.mcp.schemas import PlanDef, ToolDef, TransitionDef
from anchor.plan.plan import Plan
from loguru import logger

DIR_PATH = Path(__file__).resolve().parent

with open(os.path.join(DIR_PATH, "prompts", "expr_syntax_short.md")) as f:
    EXPR_SYNTAX_PROMPT = f.read()
with open(os.path.join(DIR_PATH, "prompts", "plan_format_short.md")) as f:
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
    plan_json : dict | None
        Raw JSON dict as produced by the LM (available even when parsing fails).
    error : str | None
        Human-readable error message, or None on success.
    """
    plan: Plan | None
    plan_def: PlanDef | None
    plan_json: dict | None
    error: str | None

    @property
    def ok(self) -> bool:
        return self.plan is not None


# ---------------------------------------------------------------------------
# Planner signature and helpers
# ---------------------------------------------------------------------------

class _PlanSignature(dspy.Signature):
    """Generate a PGAS plan JSON from a task description and available tools."""

    task: str = dspy.InputField(
        desc="Natural-language description of the task the agent should perform."
    )
    verifier_msg: str = dspy.InputField(
        desc="Error message from the verifier regarding the previous attempt."
    )
    available_tools: str = dspy.InputField(
        desc=(
            "JSON array describing every tool the agent may use.  Each element "
            "has: name (str), description (str), parameters (list of {name, type}), "
            "and optionally contract ({params, result_type, pre?, post?})."
        )
    )
    available_types: str = dspy.InputField(
        desc="Types available for annotating parameters, separated by semi-colons."
    )
    custom_data_models: dict[str, List[str]] = dspy.InputField(
        desc="Custom data models and their fields"
    )
    history: dspy.History = dspy.InputField()
    plan_json: str = dspy.OutputField(
        desc=(
            "A complete plan JSON object following the Plan Format specification.  "
            "Output only the raw JSON object."
        )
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


def _plan_json_to_def(plan_json: dict) -> PlanDef:
    """Convert a raw plan dict (as produced by the LM) into a PlanDef."""
    transitions = [
        TransitionDef(
            src=t["src"],
            dst=t["dst"],
            action=t["action"],
            args=t.get("args", []),
            guard=t.get("guard"),
            update=t.get("update", {}),
        )
        for t in plan_json.get("transitions", [])
    ]
    return PlanDef(
        states=plan_json["states"],
        initial_state=plan_json["initial_state"],
        accepting=plan_json["accepting"],
        variables=plan_json.get("variables", {}),
        transitions=transitions,
        input_constraints=plan_json.get("input_constraints", {}),
    )


# ---------------------------------------------------------------------------
# Planner module
# ---------------------------------------------------------------------------

class Planner(dspy.Module):
    """DSPy module that generates an Anchor Plan from a task description.

    The LM is instructed with the full Plan Format and Expression DSL
    reference (``PLAN_FORMAT_PROMPT`` + ``EXPR_SYNTAX_PROMPT``).  Its output
    is a JSON string that is:

      1. Parsed as JSON.
      2. Converted to a ``PlanDef`` via :func:`_plan_json_to_def`.
      3. Compiled into an Anchor ``Plan`` via
         :func:`anchor.mcp.plan_builder.build_plan`.

    Parameters
    ----------
    tool_defs : dict[str, ToolDef] | None
        Default tool definitions made available to every ``forward()`` call.
        Can be overridden per-call.
    """

    def __init__(self, tool_defs: dict[str, ToolDef] | None = None, lm=None) -> None:
        super().__init__()
        self._tool_defs: dict[str, ToolDef] = tool_defs or {}
        self._predict = dspy.Predict(_PlanSignature, lm=lm)
        self._predict.signature = self._predict.signature.with_instructions(
            "Generate a PGAS plan JSON for the given task. You must follow the below provided format and syntax.\n\n"
            + PLAN_FORMAT_PROMPT
            + "\n\n"
            + EXPR_SYNTAX_PROMPT
        )
        self.prev_turns = dspy.History(messages=[])

    def forward(
        self,
        task: str,
        verifier_msg: str,
        tool_defs: List[ToolDef] | None = None,
        type_ctx: dict[type, z3.SortRef] = {}
    ) -> PlannerResult:
        """Generate a plan for *task*.

        Parameters
        ----------
        task : str
            Natural-language task description.
        verifier_msg : str
            Message to include in the verification prompt.
        tool_defs : dict[str, ToolDef] | None
            Tool definitions to use.  Falls back to those provided at
            construction when ``None``.
        type_ctx : dict[type, z3.SortRef]
            Mapping of Python types to Z3 sorts for custom data models.

        Returns
        -------
        PlannerResult
        """
        effective_tools = tool_defs if tool_defs is not None else self._tool_defs
        typing_ctx = {
            type_to_str(ty): sort
            for ty, sort in type_ctx.items()
        }
        avail_types = "; ".join(ty for ty in typing_ctx.keys())
        avail_tools = _tool_defs_to_json(effective_tools)
        custom_data_models = {}
        for ty in type_ctx.keys():
            if _is_data_model(ty):
                tname = type_to_str(ty)
                fields = _extract_fields(ty)
                custom_data_models[tname] = [fname for (fname, _) in fields]
        pred = self._predict(
            task=task,
            verifier_msg=verifier_msg,
            history=self.prev_turns,
            custom_data_models=custom_data_models,
            available_tools=avail_tools,
            available_types=avail_types,
        )
        self.prev_turns.messages.append({
            "task": task,
            "verifier_msg": verifier_msg,
            "available_tools": avail_tools,
            **pred
        })

        # Strip markdown fences the LM may add around the JSON
        raw = pred.plan_json.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]          # drop opening fence line
            raw = raw.rsplit("```", 1)[0].strip()  # drop closing fence

        try:
            plan_json = json.loads(raw)
        except json.JSONDecodeError as exc:
            return PlannerResult(
                plan=None, plan_def=None, plan_json=None,
                error=f"JSON parse error: {exc}",
            )

        print("Raw plan JSON from LM:", json.dumps(plan_json, indent=2))

        try:
            plan_def = _plan_json_to_def(plan_json)
        except (KeyError, TypeError, ValueError) as exc:
            return PlannerResult(
                plan=None, plan_def=None, plan_json=plan_json,
                error=f"Plan schema error: {exc}",
            )

        try:
            plan = compile_plan(plan_def, effective_tools, typing_ctx)
            plan.actions = set([t.name for t in effective_tools])
        except Exception as exc:
            traceback.print_exc()
            return PlannerResult(
                plan=None, plan_def=plan_def, plan_json=plan_json,
                error=f"Plan build error: {exc}",
            )

        return PlannerResult(plan=plan, plan_def=plan_def, plan_json=plan_json, error=None)
