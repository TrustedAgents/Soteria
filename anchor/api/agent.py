from __future__ import annotations

import json
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable, List

import dspy
import z3
import traceback

from anchor.plan.annotation import Ann, Auto
from anchor.plan.plan import Plan
from anchor.plan.transition import Context, Val, Var
from anchor.system import PGAS, Halt, SystemConfig, TraceEvent
from anchor.api.utils import compile_plan, type_to_str
from anchor.api.data_model_transformer import _extract_fields, _is_data_model
from anchor.mcp.schemas import PlanDef, TransitionDef, ToolDef
from anchor.api.utils import ToolRegistry
from loguru import logger

DIR_PATH = Path(__file__).resolve().parent

with open(os.path.join(DIR_PATH, "prompts", "expr_syntax_short.md")) as f:
    EXPR_SYNTAX_PROMPT = f.read()
with open(os.path.join(DIR_PATH, "prompts", "plan_format_short.md")) as f:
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

_EXECUTOR_INSTRUCTIONS = """\
You are an executor agent following a guarded plan. On each step you MUST:

1. Choose tool_name ONLY from the available_actions list.  Never invent or use
   an action not listed there.  If no action applies, set tool_name to '__none__'.

2. For tool_args_json, pass a JSON array of positional arguments.  When a plan
   variable holds the value you need, you MUST reference it with a '$' prefix
   (e.g. "$balance", "$query") instead of using the raw value.  Only use literal
   values (numbers, strings) for constants that are NOT tracked by the plan.

3. Consult plan_context each step — it shows the current state, available
   transitions (with their argument patterns and guards), and all variable
   names with their current values.  Match your tool call to a transition
   listed there.
"""


class _PlanStepSignature(dspy.Signature):
    """
    One step of an agent following a guarded plan.

    Output either a tool call (by filling tool_name and tool_args_json) or a
    plain text response (by setting tool_name to the sentinel '__none__').
    """

    plan_context: str = dspy.InputField(
        desc=(
            "Current plan state: state label, available transitions "
            "(with argument patterns and guards), and all plan variables "
            "with their current values."
        )
    )
    history: dspy.History = dspy.InputField(
        desc="Full conversation / tool-result history so far."
    )
    system_msg: str = dspy.InputField(
        desc="Response received from the PGAS system on the previous action, e.g., runtime errors"
    )
    available_actions: str = dspy.InputField(
        desc=(
            "Comma-separated list of permitted action names at this plan step.  "
            "You MUST choose tool_name from this list or use '__none__'."
        )
    )
    tool_name: str = dspy.OutputField(
        desc=(
            "Name of the tool to call next — MUST be one of available_actions.  "
            "Use '__none__' when producing a plain text response."
        )
    )
    tool_args_json: str = dspy.OutputField(
        desc=(
            "JSON array of positional arguments for the tool.  "
            "Use '$variable_name' (e.g. '$balance', '$query') to reference plan "
            "variables instead of their raw values.  Use literal values only for "
            "constants not tracked by the plan.  "
            "Example: [\"$amount\", 10] or [\"$query\", \"$limit\"]"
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

    def __init__(self, available_actions: list[str] | None = None, lm=None) -> None:
        super().__init__()
        self._predict = dspy.Predict(_PlanStepSignature, lm=lm)
        self._predict.signature = self._predict.signature.with_instructions(
            _EXECUTOR_INSTRUCTIONS
        )
        self._available_actions = available_actions
        self.history = dspy.History(messages=[])

    def forward(
        self,
        available_actions: list[str] | None = None,
        plan_context: str = "",
    ) -> ToolCallPrediction:
        actions = available_actions or self._available_actions or []
        current_ctx = {
            "plan_context": plan_context,
            "available_actions": ", ".join(actions)
        }
        pred = self._predict(
            plan_context=plan_context,
            history=self.history,
            available_actions=current_ctx["available_actions"]
        )

        current_ctx.update({**pred})
        self.history.messages.append(current_ctx)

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
        prev_attempt : str
            Previous attempt at generating a plan.
        tool_defs : dict[str, ToolDef] | None
            Tool definitions to use.  Falls back to those provided at
            construction when ``None``.

        Returns
        -------
        PlannerResult
        """
        effective_tools = tool_defs if tool_defs is not None else self._tool_defs
        typing_ctx = {
            type_to_str(ty): sort
            for ty, sort in type_ctx.items()
        }
        avail_types = "; ".join(type_to_str(ty) for ty in type_ctx.keys())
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


# ---------------------------------------------------------------------------
# LM configuration
# ---------------------------------------------------------------------------

def load_config() -> dict[str, str]:
    """Load LM configuration from .anchor-settings.json in the current directory."""
    config_path = Path(__file__).parent.parent / ".anchor-settings.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            "LM configuration file '.anchor-settings.json' not found in the current directory."
        )
    with open(config_path) as f:
        return json.load(f)

def create_lm(
    model: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    **kwargs: Any,
) -> dspy.LM:
    """Create a DSPy language model instance *without* setting it as the global default.

    Use this to build separate LM instances for the planner and executor.

    Parameters
    ----------
    model : str | None
        Model identifier.  Use ``"openai/<name>"`` for OpenAI-compatible APIs
        (e.g. ``"openai/gpt-4o"``, ``"openai/meta-llama/Llama-3-70b"``).
        Falls back to ``.anchor-settings.json`` when ``None``.
    api_base : str | None
        Base URL for the API endpoint.  Falls back to config file when ``None``.
    api_key : str | None
        API key.  Falls back to config file when ``None``.
    **kwargs
        Additional keyword arguments forwarded to ``dspy.LM``
        (e.g. ``temperature``, ``max_tokens``).

    Returns
    -------
    dspy.LM
        The language model instance.

    Examples
    --------
    >>> planner_lm = create_lm("openai/gpt-4o", api_key="sk-...")
    >>> executor_lm = create_lm("openai/gpt-3.5-turbo", api_key="sk-...")
    """
    if model is None or api_base is None or api_key is None:
        logger.info("loading default config from .anchor-settings.json")
        config = load_config()
        model = model or config.get("model")
        api_base = api_base or config.get("base_url")
        api_key = api_key or config.get("api_key")
        if not (model and api_base and api_key):
            raise ValueError(
                "Incomplete LM configuration. Please provide 'model', 'api_base', and 'api_key' either as arguments or in .anchor-settings.json."
            )
    lm_kwargs: dict[str, Any] = {}
    if api_base is not None:
        lm_kwargs["api_base"] = api_base
    if api_key is not None:
        lm_kwargs["api_key"] = api_key
    lm_kwargs.update(kwargs)
    return dspy.LM(model, **lm_kwargs)


def configure_lm(
    model: str | None = "openai/gpt-4o",
    api_base: str | None = None,
    api_key: str | None = None,
    **kwargs: Any,
) -> dspy.LM:
    """Create a DSPy language model and set it as the global default.

    Supports OpenAI API and OpenAI-compatible local deployments
    (vLLM, Ollama, llama.cpp, etc.).  To create an LM *without* setting the
    global default (e.g. for per-agent models), use :func:`create_lm`.

    Parameters
    ----------
    model : str
        Model identifier.  Use ``"openai/<name>"`` for OpenAI-compatible APIs
        (e.g. ``"openai/gpt-4o"``, ``"openai/meta-llama/Llama-3-70b"``).
    api_base : str | None
        Base URL for the API endpoint.  Required for local deployments
        (e.g. ``"http://localhost:8000/v1"``).
    api_key : str | None
        API key.  For local deployments without auth, pass any non-empty
        string (e.g. ``"local"``).
    **kwargs
        Additional keyword arguments forwarded to ``dspy.LM``
        (e.g. ``temperature``, ``max_tokens``).

    Returns
    -------
    dspy.LM
        The configured language model instance.

    Examples
    --------
    >>> configure_lm("openai/gpt-4o", api_key="sk-...")
    >>> configure_lm("openai/llama3", api_base="http://localhost:8000/v1", api_key="local")
    """
    lm = create_lm(model=model, api_base=api_base, api_key=api_key, **kwargs)
    dspy.configure(lm=lm)
    return lm


# ---------------------------------------------------------------------------
# Agent result
# ---------------------------------------------------------------------------

@dataclass
class AgentResult:
    """Result of a plan-guarded agent loop execution.

    Attributes
    ----------
    success : bool
        ``True`` if the agent reached an accepting state.
    final_config : SystemConfig | None
        Final system configuration on success, ``None`` on halt.
    halt : Halt | None
        Halt sentinel on postcondition violation, ``None`` on success.
    trace : list[TraceEvent]
        Ordered log of every transition rule that fired.
    output_history : list
        All outputs produced by the executor (most recent first).
    """
    success: bool
    final_config: SystemConfig | None
    halt: Halt | None
    trace: list[TraceEvent]
    output_history: list[Any]


# ---------------------------------------------------------------------------
# Internal helpers for the agent loop
# ---------------------------------------------------------------------------

class _ExecutorAgent:
    """Stateful wrapper making :class:`Executor` compatible with PGAS's
    ``agent`` callable.

    Accumulates conversation history and passes available actions from the
    current plan state to the Executor on each call.
    """

    def __init__(self, executor: Executor, plan: Plan, initial_label: str, context: Context) -> None:
        self.executor = executor
        self.plan = plan
        self.current_label = initial_label
        self.context: Context = context

    def _build_plan_context(self) -> str:
        """Build a rich plan-context string for the current step."""
        label = self.current_label
        outgoing = self.plan.transitions_from(label)
        lines = [f"Current state: {label}"]

        # Variable bindings
        if self.context:
            var_lines = [f"  ${k} = {v!r}" for k, v in self.context.items()]
            lines.append("Variables:\n" + "\n".join(var_lines))

        # Available transitions from current state
        lines.append("Available transitions:")
        for t in outgoing:
            args_str = ", ".join(
                f"${a.name}" if isinstance(a, Var) else repr(a)
                for a in t.args
            )
            guard_str = f" [when {t.guard}]" if not z3.is_true(t.guard) else ""
            lines.append(f"  {t.action}({args_str}) -> {t.dst}{guard_str}")

        return "\n".join(lines)

    def __call__(self, message: Any) -> ToolCallPrediction:
        self.history.append(str(message))
        outgoing = self.plan.transitions_from(self.current_label)
        available = sorted({t.action for t in outgoing})
        plan_context = self._build_plan_context()
        prediction = self.executor(
            available_actions=available,
            plan_context=plan_context,
        )
        return prediction


def _var_aware_parse_call(
    output: Any,
) -> tuple[str, tuple[Var | Val, ...]] | None:
    """Parse :class:`ToolCallPrediction` into ``(action, args)`` preserving
    ``Var`` references.

    String arguments starting with ``$`` are converted to ``Var`` so they
    match the transition's declared argument pattern during the enabled-check.
    """
    if not isinstance(output, ToolCallPrediction) or output.tool_name is None:
        return None
    args: list[Var | Val] = []
    logger.info(f"Chosen args: {output.tool_args}")
    for arg in output.tool_args or ():
        if isinstance(arg, str) and arg.startswith("$"):
            args.append(Var(arg[1:]))
        else:
            args.append(arg)
    return (output.tool_name, tuple(args))


def _plan_summary(plan: Plan) -> str:
    """Generate a concise human-readable plan summary for the executor prompt."""
    lines = [
        f"Initial state: {plan.initial_label}",
        f"Accepting states: {', '.join(sorted(plan.accepting))}",
        "Transitions:",
    ]
    for t in plan.transitions:
        args_str = ", ".join(
            f"${a.name}" if isinstance(a, Var) else repr(a)
            for a in t.args
        )
        guard_str = f" [when {t.guard}]" if not z3.is_true(t.guard) else ""
        lines.append(f"  {t.src} --{t.action}({args_str})--> {t.dst}{guard_str}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

class AgentLoop:
    """Plan-guarded agent loop.

    Orchestrates a DSPy :class:`Executor` under :class:`PGAS` guardrails.
    Accepts either a pre-built :class:`Plan` or generates one from a task
    description using the :class:`Planner` module.

    Parameters
    ----------
    plan : Plan | None
        Pre-built plan.  If ``None``, a *planner* must be provided to
        generate one at run time.
    executor : Executor | None
        DSPy executor module for single-step agent decisions.
        Defaults to a new :class:`Executor`.
    planner : Planner | None
        Plan generator module.  Used when *plan* is ``None``.
    executor_lm : dspy.LM | None
        Language model for the executor.  Ignored when an *executor*
        instance is provided directly.  When ``None``, the executor
        uses the global DSPy default.
    planner_lm : dspy.LM | None
        Language model for the planner.  Ignored when a *planner*
        instance is provided directly.  When ``None``, the planner
        uses the global DSPy default.
    tool_defs : dict[str, ToolDef] | None
        Tool definitions (used for plan generation and contract compilation).
    tool_registry : ToolRegistry | None
        Registry mapping action names to Python callables for execution.
    policy : callable | None
        Intervention policy ``(label, action, args) -> Ann``.
        Defaults to :class:`Auto` for all actions.
    specs : list[str] | None
        Specification strings (e.g. from policy documents).  Included in
        the planning prompt when generating a plan, and shown to the
        executor for context.
    verify : bool
        If ``True`` (default), run plan well-formedness checks before
        execution.
    """

    def __init__(
        self,
        plan: Plan | None = None,
        executor: Executor | None = None,
        planner: Planner | None = None,
        executor_lm: dspy.LM | None = None,
        planner_lm: dspy.LM | None = None,
        tool_registry: ToolRegistry | None = None,
        policy: Callable[[str, str, tuple[Val, ...]], Ann] | None = None,
        specs: list[str] | None = None,
        verify: bool = True,
    ) -> None:
        self.plan = plan
        self.executor = executor or Executor(lm=executor_lm)
        self.planner = planner or (Planner(tool_defs=tool_registry.tool_defs, lm=planner_lm) if planner_lm else Planner(tool_defs=tool_registry.tool_defs))
        self.tool_registry = tool_registry or ToolRegistry()
        self.policy = policy
        self.specs = specs
        self.verify = verify

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        task: str,
        user_context: Context | None = None,
        max_steps: int = 10,
    ) -> AgentResult:
        """Run the agent loop to completion.

        Parameters
        ----------
        task : str
            Natural-language task description for the agent.
        user_context : dict[str, Val] | None
            Initial variable bindings (e.g. ``{"budget": 1000}``).
        max_steps : int
            Maximum number of PGAS transition steps before aborting.

        Returns
        -------
        AgentResult

        Raises
        ------
        ValueError
            If no plan is provided and no Planner is configured.
        RuntimeError
            If plan generation or verification fails, or the step limit
            is exceeded.
        """
        plan = self._resolve_plan(task)

        # Build enriched prompt with plan structure and specs.
        preamble_parts: list[str] = [f"Plan:\n{_plan_summary(plan)}"]
        if self.specs:
            preamble_parts.append(
                "Specifications:\n" + "\n".join(f"- {s}" for s in self.specs)
            )
        preamble_parts.append(f"Task: {task}")
        enriched_task = "\n\n".join(preamble_parts)

        initial_sigma = dict(plan.initial_context)
        initial_sigma.update(user_context or {})
        agent = _ExecutorAgent(self.executor, plan, plan.initial_label, initial_sigma)

        def _available_actions_at(label: str) -> list[str]:
            return sorted({t.action for t in plan.transitions_from(label)})

        pgas = PGAS(
            plan=plan,
            policy=self.policy or (lambda _l, _f, _a: Auto()),
            parse_call=_var_aware_parse_call,
            eval_action=self.tool_registry.eval_action,
            err_tool_call=lambda f, args, reason: (
                f"Error calling {f}({args}): {reason}. "
                f"Available actions at current state: "
                f"{', '.join(_available_actions_at(agent.current_label))}. "
                f"Plan variables: {', '.join(f'${k}' for k in agent.context)}. "
                f"Please choose from the available actions and use $variable references."
            ),
            err_guard=lambda f, val: (
                f"Postcondition violated for {f}: result={val}"
            ),
            continue_prompt=lambda label, sigma: (
                f"Continue from state '{label}'. "
                f"Available actions: {', '.join(_available_actions_at(label))}. "
                f"Variables: {sigma}. "
                f"Choose an available action to proceed."
            ),
        )

        config = pgas.initial_config(agent, user_context or {}, enriched_task)

        # Step loop with label tracking between the PGAS and the executor.
        for _ in range(max_steps):
            if pgas.is_accepting(config):
                return AgentResult(
                    success=True,
                    final_config=config,
                    halt=None,
                    trace=config.trace,
                    output_history=config.output_history,
                )

            result = pgas.step(config)

            if isinstance(result, Halt):
                return AgentResult(
                    success=False,
                    final_config=None,
                    halt=result,
                    trace=result.trace,
                    output_history=config.output_history,
                )

            config = result
            # Keep the executor agent in sync with the plan state.
            agent.current_label = config.plan_id.label
            agent.context = config.plan_id.context
            print(f"After step trace: {config.trace[-1]}")

        raise RuntimeError(
            f"Agent loop exceeded {max_steps} steps without reaching "
            f"an accepting state (current: {config.plan_id.label!r})"
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _resolve_plan(self, task: str, num_retries: int = 5) -> Plan:
        """Return the plan, generating one via the Planner if needed."""
        if self.plan is not None:
            return self.plan

        if self.planner is None:
            raise ValueError(
                "No plan provided and no Planner configured. "
                "Supply either a Plan or a Planner to generate one."
            )

        # Incorporate specs into the planning prompt.
        planning_task = task
        if self.specs:
            specs_block = "\n".join(f"- {s}" for s in self.specs)
            planning_task = f"Specifications:\n{specs_block}\n\nTask: {task}"

        result = None
        verifier_msg = ''
        for attempt in range(num_retries):
            result = self.planner(planning_task,
                    verifier_msg,
                    self.tool_registry.tool_defs,
                    type_ctx=self.tool_registry.typing_ctx)

            # Plan generation failed (JSON/schema/build error) — feed error back and retry.
            if not result.ok:
                logger.warning(f"Plan generation failed (attempt {attempt + 1}): {result.error}")
                verifier_msg = (f"\n\nError on attempt {attempt + 1}: {result.error}"
                                f"\nPlease fix the plan and try again.")
                continue

            if not self.verify:
                return result.plan

            # Verification — feed failure back and retry.
            try:
                self._verify_plan(result.plan)
                logger.info("Plan verification succeeded.")
                return result.plan
            except RuntimeError as exc:
                logger.warning(f"Plan verification failed (attempt {attempt + 1}): {exc}")
                verifier_msg = (
                    f"\n\nVerification error on attempt {attempt + 1}: {exc}"
                    f"\nBad plan: {result.plan_json}"
                    f"\nPlease generate a corrected plan."
                )

        last_error = result.error if (result and not result.ok) else "verification failed"
        raise RuntimeError(
            f"Failed to generate a valid plan after {num_retries} attempts. "
            f"Last error: {last_error}"
        )

    @staticmethod
    def _verify_plan(plan: Plan) -> None:
        """Run well-formedness checks; raise on failure."""
        from anchor.verify.progress import (
            guard_feasible,
            precondition_feasible,
            structurally_reach,
        )

        for t in plan.transitions:
            if t.action not in plan.actions:
                raise RuntimeError(
                    f"Transition action {t.action!r} not in plan actions {plan.actions}"
                )

        plan.populate_value_summaries()

        if not structurally_reach(plan):
            raise RuntimeError(
                "Plan verification failed: not all reachable states "
                "can reach an accepting state"
            )
        ok, msg = guard_feasible(plan)
        if not ok:
            raise RuntimeError(f"Plan verification failed: {msg}")
        ok, msg = precondition_feasible(plan)
        if not ok:
            raise RuntimeError(f"Plan verification failed: {msg}")
