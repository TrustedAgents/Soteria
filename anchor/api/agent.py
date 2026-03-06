"""
DSPy-based implementations of the three auxiliary parsing/evaluation functions.

Instead of the agent returning an opaque string that requires text parsing,
DSPyPlanAgent produces a ToolCallPrediction — a structured object whose fields
are already parsed by DSPy.  parse_f / parse_v then become trivial accessors.

This is the "manual tool handling" approach: DSPy handles the LM call and
structured output formatting, but does NOT execute the tool.  Execution is
left to the plan guardrail in AgenticSystem.step(), which decides whether
the requested action is permitted before calling eval_action.

Usage
-----
    import dspy
    from anchor.plan import AgenticSystem, Plan, SystemConfig
    from anchor.dspy import DSPyPlanAgent, ToolRegistry, dspy_parse_f, dspy_parse_v

    registry = ToolRegistry({
        "lookupWeather": lookup_weather_fn,
        "searchFlight":  search_flight_fn,
    })
    agent = DSPyPlanAgent()

    system = AgenticSystem(
        plan=plan,
        policy=policy,
        max_retries=3,
        parse_f=dspy_parse_f,
        parse_v=dspy_parse_v,
        eval_action=registry.eval_action,
        err_tool_call=...,
        err_guard=...,
        continue_prompt=...,
    )
    config = SystemConfig(agent=agent, ...)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable

import dspy

from anchor.plan.plan import Plan
from anchor.plan.transition import Context, Val
from anchor.mcp.plan_builder import build_plan
from anchor.mcp.schemas import PlanDef, TransitionDef, ToolDef

DIR_PATH = Path(__file__).resolve().parent

with open(os.path.join(DIR_PATH, "prompts", "expr_syntax.md")) as f:
    EXPR_SYNTAX_PROMPT = f.read()
with open(os.path.join(DIR_PATH, "prompts", "plan_format.md")) as f:
    PLAN_FORMAT_PROMPT = f.read()


# ---------------------------------------------------------------------------
# Structured output of the DSPy plan agent
# ---------------------------------------------------------------------------

@dataclass
class ToolCallPrediction:
    """
    Output of DSPyPlanAgent.forward().

    tool_name  : action name requested by the LLM, or None for a text-only step
    tool_args  : positional argument tuple for the tool, or None
    text       : the LLM's prose / reasoning (always present)
    """
    tool_name: str | None
    tool_args: tuple[Val, ...] | None
    text: str


# ---------------------------------------------------------------------------
# DSPy Signature
# ---------------------------------------------------------------------------

class _PlanStepSignature(dspy.Signature):
    """
    One step of an agent following a guarded plan.

    Output either a tool call (by filling tool_name and tool_args_json) or a
    plain text response (by setting tool_name to the sentinel '__none__').
    """

    history: str = dspy.InputField(
        desc="Full conversation / tool-result history so far."
    )
    available_actions: str = dspy.InputField(
        desc="Comma-separated list of permitted action names at this plan step."
    )
    tool_name: str = dspy.OutputField(
        desc=(
            "Name of the tool to call next.  "
            "Use '__none__' when producing a plain text response."
        )
    )
    tool_args_json: str = dspy.OutputField(
        desc=(
            "JSON array of positional arguments for the tool, e.g., ['$x', '$y', 42], etc"
            "*Always* refer to the variable names instead of the raw values."
            "Please see Expression DSL Syntax for more detail."
        )
    )
    response: str = dspy.OutputField(
        desc="Prose response or reasoning.  Always fill this field."
    )


# ---------------------------------------------------------------------------
# DSPy module
# ---------------------------------------------------------------------------

class Executor(dspy.Module):
    """
    Single-step plan agent.

    Wraps dspy.Predict(_PlanStepSignature).  The LM outputs tool_name,
    tool_args_json, and a prose response; this module parses them into a
    ToolCallPrediction without executing the tool.

    Parameters
    ----------
    available_actions:
        If provided, this fixed list is passed to every forward() call.
        If None, the caller must pass available_actions= at call time.
    """

    def __init__(self, available_actions: list[str] | None = None) -> None:
        super().__init__()
        self._predict = dspy.Predict(_PlanStepSignature)
        self._available_actions = available_actions

    def forward(
        self,
        history: str,
        available_actions: list[str] | None = None,
    ) -> ToolCallPrediction:
        actions = available_actions or self._available_actions or []
        pred = self._predict(
            history=history,
            available_actions=", ".join(actions),
        )

        raw_name = pred.tool_name.strip()

        if raw_name == "__none__":
            return ToolCallPrediction(tool_name=None, tool_args=None, text=pred.response)

        # Parse positional args from JSON array
        try:
            args_list: list[Any] = json.loads(pred.tool_args_json)
            if not isinstance(args_list, list):
                raise ValueError("Expected JSON array")
            tool_args = tuple(args_list)
        except (json.JSONDecodeError, ValueError):
            # Malformed JSON — fall back to no-tool-call so the guardrail
            # reports the error rather than crashing.
            return ToolCallPrediction(tool_name=None, tool_args=None, text=pred.response)

        return ToolCallPrediction(tool_name=raw_name, tool_args=tool_args, text=pred.response)


# ---------------------------------------------------------------------------
# parse_f / parse_v  implementations for AgenticSystem
# ---------------------------------------------------------------------------

def dspy_parse_f(output: ToolCallPrediction) -> str | None:
    """
    ParseF implementation for DSPyPlanAgent outputs.

    Reads tool_name directly from the ToolCallPrediction — no text parsing.
    """
    return output.tool_name


def dspy_parse_v(
    output: ToolCallPrediction,
    sigma: Context,
) -> tuple[Val, ...] | None:
    """
    ParseV implementation for DSPyPlanAgent outputs.

    Arguments starting with ``$`` are treated as variable references:
    ``"$x"`` resolves to ``sigma["x"]`` if present, otherwise kept as-is.
    All other arguments are taken as literal Val.
    """
    if output.tool_args is None:
        return None
    resolved: list[Val] = []
    for arg in output.tool_args:
        if isinstance(arg, str) and arg.startswith("$"):
            var_name = arg[1:]
            resolved.append(sigma[var_name] if var_name in sigma else arg)
        else:
            resolved.append(arg)
    return tuple(resolved)

def dspy_parse_call(
    output: ToolCallPrediction,
    sigma: Context,
) -> tuple[str, tuple[Val, ...]] | None:
    """
    Convenience function to parse both f and v at once.

    Returns (f, v) or None if no tool call was predicted.
    """
    f = dspy_parse_f(output)
    if f is None:
        return None
    v = dspy_parse_v(output, sigma)
    if v is None:
        return None
    return f, v


# ---------------------------------------------------------------------------
# Tool registry  (eval_action)
# ---------------------------------------------------------------------------

class ToolRegistry:
    """
    Maps action names to Python callables and provides eval_action.

      eval_action(f, args) → (result, None)      on success
                           → (None, error_str)   on failure
    """

    def __init__(self, tools: dict[str, Callable[..., Val]] | None = None) -> None:
        self.tools: dict[str, Callable[..., Val]] = tools or {}

    def register(self, name: str, fn: Callable[..., Val]) -> None:
        self.tools[name] = fn

    def eval_action(
        self,
        action: str,
        args: tuple[Val, ...],
    ) -> tuple[Val, None] | tuple[None, str]:
        fn = self.tools.get(action)
        if fn is None:
            return None, f"Unknown action: {action!r}"
        try:
            result = fn(*args)
            return result, None
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)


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
    available_tools: str = dspy.InputField(
        desc=(
            "JSON array describing every tool the agent may use.  Each element "
            "has: name (str), description (str), parameters (list of {name, type}), "
            "and optionally contract ({params, result_type, pre?, post?})."
        )
    )
    plan_json: str = dspy.OutputField(
        desc=(
            "A complete plan JSON object following the Plan Format specification.  "
            "Output only the raw JSON object — no markdown fences, no prose."
        )
    )


def _tool_defs_to_json(tool_defs: dict[str, ToolDef]) -> str:
    """Serialise a ToolDef mapping to a compact JSON string for the planner prompt."""
    entries = []
    for name, td in tool_defs.items():
        entry: dict[str, Any] = {
            "name": name,
            "description": td.description,
            "parameters": [{"name": p.name, "type": p.type} for p in td.parameters],
        }
        if td.contract_def is not None:
            cd = td.contract_def
            contract: dict[str, Any] = {
                "params": [{"name": p.name, "type": p.type} for p in cd.params],
                "result_type": cd.result_type,
            }
            if cd.pre:
                contract["pre"] = cd.pre
            if cd.post:
                contract["post"] = cd.post
            entry["contract"] = contract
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

    def __init__(self, tool_defs: dict[str, ToolDef] | None = None) -> None:
        super().__init__()
        self._tool_defs: dict[str, ToolDef] = tool_defs or {}
        self._predict = dspy.Predict(_PlanSignature)
        self._predict.signature = self._predict.signature.with_instructions(
            "Generate a PGAS plan JSON for the given task.\n\n"
            + PLAN_FORMAT_PROMPT
            + "\n\n"
            + EXPR_SYNTAX_PROMPT
        )

    def forward(
        self,
        task: str,
        tool_defs: dict[str, ToolDef] | None = None,
    ) -> PlannerResult:
        """Generate a plan for *task*.

        Parameters
        ----------
        task : str
            Natural-language task description.
        tool_defs : dict[str, ToolDef] | None
            Tool definitions to use.  Falls back to those provided at
            construction when ``None``.

        Returns
        -------
        PlannerResult
        """
        effective_tools = tool_defs if tool_defs is not None else self._tool_defs
        pred = self._predict(
            task=task,
            available_tools=_tool_defs_to_json(effective_tools),
        )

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

        try:
            plan_def = _plan_json_to_def(plan_json)
        except (KeyError, TypeError, ValueError) as exc:
            return PlannerResult(
                plan=None, plan_def=None, plan_json=plan_json,
                error=f"Plan schema error: {exc}",
            )

        try:
            plan = build_plan(plan_def, effective_tools)
        except Exception as exc:
            return PlannerResult(
                plan=None, plan_def=plan_def, plan_json=plan_json,
                error=f"Plan build error: {exc}",
            )

        return PlannerResult(plan=plan, plan_def=plan_def, plan_json=plan_json, error=None)
