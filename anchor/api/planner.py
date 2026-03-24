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
from anchor.utils.compile import ToolRegistry, compile_plan, type_to_str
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
    history: dspy.History = dspy.InputField()
    plan_json: str = dspy.OutputField(
        desc=(
            "A complete plan JSON object following the Plan Format specification.  "
            "Output only the raw JSON object."
        )
    )
    response: str = dspy.OutputField(
        desc="Prose response or reasoning. Always fill this field."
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
        halting=plan_json.get("halting", []),
        variables=plan_json.get("variables", {}),
        transitions=transitions,
        initial_ctx=plan_json.get("initial_ctx", {}),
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

    def __init__(self, tool_registry: ToolRegistry, policy_desc: str | None = None, lm=None) -> None:
        super().__init__()
        self.tool_registry = tool_registry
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

        self._predict = dspy.Predict(_PlanSignature, lm=lm)
        self._predict.signature = self._predict.signature.with_instructions(
            "Generate a PGAS plan JSON for the given task. You must follow the below provided format and syntax.\n\n"
            + PLAN_FORMAT_PROMPT
            + "\n\n"
            + EXPR_SYNTAX_PROMPT
            + "\n\n"
            + "Available actions (tools), JSON array describing every tool the agent may use.  Each element"
            "has: name (str), description (str), parameters (list of {name, type}), "
            "and optionally contract ({params, result_type, pre?, post?}):\n"
            + avail_tools
            + "\n\n"
            + "Available types:\n"
            + avail_types
            + "\n\n"
            + "Custom data model (<name>: <schema>):\n"
            + data_models
            + "\n\n"
            + "Constructor names for calling `make_model(...; <type>.<ctor>)` (<name>: [(<constructor_name>, <parameters>)]):\n"
            + "\t\n".join(f"{name}: {ctors}" for name, ctors in z3_types.items())
            + "\n\n"
            + f"Policy that the plan must follow:\n{self._policy_desc}"
        )
        self.prev_turns = dspy.History(messages=[])

    def forward(
        self,
        task: str,
        verifier_msg: str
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
        logger.info(f"[Planner] Generating plan for task: {task}")
        pred = self._predict(
            task=task,
            verifier_msg=verifier_msg,
            history=self.prev_turns,
        )
        self.prev_turns.messages.append({
            "task": task,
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

        # Strip markdown fences the LM may add around the JSON
        raw_plan_json = _drop_fence(pred.plan_json)

        try:
            plan_json = json.loads(raw_plan_json)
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
            plan = compile_plan(plan_def, self.tool_registry)
            plan.actions = set([t.name for t in self.tool_registry.defs.values()])
        except Exception as exc:
            traceback.print_exc()
            return PlannerResult(
                plan=None, plan_def=plan_def, plan_json=plan_json,
                error=f"Plan build error: {exc}",
            )

        return PlannerResult(plan=plan, plan_def=plan_def, plan_json=plan_json, error=None)
