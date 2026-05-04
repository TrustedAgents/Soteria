"""Agent loop — assembles Planner and Executor under PGAS guardrails."""

from __future__ import annotations

from collections import defaultdict
import json
import re
from dataclasses import dataclass
from pathlib import Path
import traceback
from typing import Any, Callable

import dspy
import z3

from soteria.plan.annotation import Ann, Auto
from soteria.plan.plan import Plan
from soteria.plan.transition import ConcreteState, Val, Var
from soteria.system import PGAS, Halt, PlanID, Rule, Snapshot, SystemConfig, TraceEvent
from soteria.api.executor import Executor, ToolCallPrediction
from soteria.api.planner import Planner, PlannerResult
from soteria.api.decomposer import Decomposer, Blueprint, format_for_planner
from soteria.api.error_handlers import format_error_feedback
from soteria.utils.compile import PlanRegistry, ToolRegistry
from soteria.utils.expr_parser import _tokenize
from soteria.utils.unrolling import unroll_loops
from soteria.verify.language.core import Spec
from soteria.verify.verifier import verify_plan
from loguru import logger


from soteria.utils.exceptions import UnrecoverableError, VerificationError


# ---------------------------------------------------------------------------
# Telemetry — re-exported from soteria.utils.telemetry
# ---------------------------------------------------------------------------

from soteria.utils.telemetry import (  # noqa: F401
    PlannerAttemptMetrics,
    Timer,
    Telemetry,
    TurnTelemetry,
    PlanMilestones,
    VerificationMetrics,
    VerificationDetail,
)


def _get_lm(module: dspy.Module) -> dspy.LM | None:
    """Get the LM used by a DSPy module's internal Predict."""
    predict = getattr(module, '_predict', None)
    if predict is not None:
        lm = getattr(predict, 'lm', None)
        if lm is None:
            lm = (predict.config or {}).get('lm')
        return lm or dspy.settings.lm
    return dspy.settings.lm


def _usage_from_entry(entry: dict) -> tuple[int, int]:
    """Extract (input_tokens, output_tokens) from a single LM history entry.

    Tries the ``usage`` dict first (populated by litellm on non-cached
    calls).  When usage is empty (DSPy disk-cache hit), falls back to
    ``litellm.token_counter`` over the prompt messages and output text.
    """
    raw = entry.get('usage') if isinstance(entry, dict) else getattr(entry, 'usage', None)
    if raw:
        if isinstance(raw, dict):
            i = raw.get('prompt_tokens', 0) or raw.get('input_tokens', 0) or 0
            o = raw.get('completion_tokens', 0) or raw.get('output_tokens', 0) or 0
        else:
            i = getattr(raw, 'prompt_tokens', 0) or getattr(raw, 'input_tokens', 0) or 0
            o = getattr(raw, 'completion_tokens', 0) or getattr(raw, 'output_tokens', 0) or 0
        if i or o:
            return i, o

    # Fallback: estimate from prompt messages and output text.
    model = entry.get('model', '') if isinstance(entry, dict) else ''
    messages = entry.get('messages', []) if isinstance(entry, dict) else []
    outputs = entry.get('outputs', []) if isinstance(entry, dict) else []
    try:
        import litellm
        i = litellm.token_counter(model=model, messages=messages) if messages else 0
        o_text = " ".join(str(x) for x in outputs) if outputs else ""
        o = litellm.token_counter(model=model, text=o_text) if o_text else 0
        return i, o
    except Exception:
        return 0, 0


def _sum_usage(lm: dspy.LM | None, start_idx: int) -> tuple[int, int]:
    """Sum prompt/completion tokens from ``lm.history[start_idx:]``.

    Handles both dict-style usage (standard DSPy/litellm) and object-style
    usage (e.g. ``litellm.Usage`` or custom LM implementations).  Falls
    back to ``litellm.token_counter`` when DSPy's disk cache strips usage.
    """
    if lm is None:
        return 0, 0
    inp, out = 0, 0
    for entry in lm.history[start_idx:]:
        i, o = _usage_from_entry(entry)
        inp += i
        out += o
    return inp, out


# ---------------------------------------------------------------------------
# LM configuration
# ---------------------------------------------------------------------------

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
        Model identifier in ``"provider/model-name"`` format.  Supports any
        provider available through DSPy/litellm, including:

        - ``"openai/gpt-4o"``
        - ``"anthropic/claude-sonnet-4-20250514"``
        - ``"azure/my-deployment"``
        - ``"openai/llama3"`` (local via Ollama with *api_base*)
        - ``"snowflake/claude-opus-4-6"`` (Snowflake Cortex)

        Falls back to ``.soteria/settings.json`` when ``None``.
    api_base : str | None
        Base URL for the API endpoint.  Required for local deployments
        (e.g. ``"http://localhost:8000/v1"``).  Falls back to settings file
        when ``None``.  Omit for hosted providers (OpenAI, Anthropic).
    api_key : str | None
        API key.  Falls back to .soteria/settings.json when ``None``.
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
    >>> executor_lm = create_lm("anthropic/claude-sonnet-4-20250514", api_key="sk-ant-...")
    >>> local_lm = create_lm("openai/llama3", api_base="http://localhost:8000/v1")
    >>> snowflake_lm = create_lm("snowflake/claude-opus-4-6")  # uses .soteria/settings.json
    """
    from soteria.settings import load_settings, resolve_api_key, get_settings_error_message

    # Optional Snowflake LM support - only available if soteria.llm module is installed
    try:
        from soteria.llm import is_snowflake_model, create_snowflake_lm
    except ImportError:
        def is_snowflake_model(model: str) -> bool:
            return False

    # Infer provider key from model for settings lookup
    provider_key = model.split("/")[0].lower() if model and "/" in model else None
    settings = load_settings(provider=provider_key)
    if model is None:
        model = settings.get("model")
    if api_base is None:
        api_base = settings.get("base_url")
    api_key = resolve_api_key(model=model, api_key=api_key)

    if not model:
        raise ValueError(
            "No model specified. Provide 'model' as an argument, "
            "in .soteria/settings.json, or via --model on the command line."
        )

    # Use custom Snowflake LM for Snowflake models (avoids litellm hostname issues)
    if is_snowflake_model(model):
        # Remove kwargs not supported by SnowflakeLM
        snowflake_kwargs = {k: v for k, v in kwargs.items() if k not in ['reasoning_effort']}
        return create_snowflake_lm(
            model=model,
            api_key=api_key,
            api_base=api_base,
            **snowflake_kwargs,
        )

    if not api_key:
        raise ValueError(get_settings_error_message(provider_key))

    lm_kwargs: dict[str, Any] = {}
    if api_base is not None:
        lm_kwargs["api_base"] = api_base
    if api_key is not None:
        lm_kwargs["api_key"] = api_key
    lm_kwargs.update(kwargs)
    return dspy.LM(model, **lm_kwargs)


def configure_lm(
    model: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    **kwargs: Any,
) -> dspy.LM:
    """Create a DSPy language model and set it as the global default.

    Supports any provider available through DSPy/litellm: OpenAI, Anthropic,
    Azure, and local deployments (vLLM, Ollama, llama.cpp, etc.).  To create
    an LM *without* setting the global default (e.g. for per-agent models),
    use :func:`create_lm`.

    Parameters
    ----------
    model : str | None
        Model identifier in ``"provider/model-name"`` format.  Examples:

        - ``"openai/gpt-4o"``
        - ``"anthropic/claude-sonnet-4-20250514"``
        - ``"azure/my-deployment"``
        - ``"openai/llama3"`` (local via Ollama with *api_base*)

        Falls back to ``.soteria/settings.json`` when ``None``.
    api_base : str | None
        Base URL for the API endpoint.  Required for local deployments
        (e.g. ``"http://localhost:8000/v1"``).  Omit for hosted providers.
    api_key : str | None
        API key.  Falls back to settings file, then provider-specific
        environment variables.  For local deployments without auth,
        pass any non-empty string (e.g. ``"local"``).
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
    >>> configure_lm("anthropic/claude-sonnet-4-20250514", api_key="sk-ant-...")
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
    telemetry: Telemetry | None = None

class _ExecutorAgent:
    """Stateful wrapper making :class:`Executor` compatible with PGAS's
    ``agent`` callable.

    Accumulates conversation history and passes available actions from the
    current plan state to the Executor on each call.
    """

    def __init__(self, executor: Executor, plan: Plan, initial_label: str, context: ConcreteState) -> None:
        self.executor = executor
        self.plan = plan
        self.current_label = initial_label
        self.context: ConcreteState = context
        self._pgas: PGAS | None = None

    def _enabled_actions(self) -> list[str]:
        """Return only guard-enabled action names at the current state.

        Filters out ``noop`` — it is a routing transition auto-fired by
        PGAS Phase 0, not a choice for the executor LLM.
        """
        if self._pgas is not None:
            actions = self._pgas.enabled_actions(self.current_label, self.context)
        else:
            actions = sorted({t.action for t in self.plan.transitions_from(self.current_label)})
        return [a for a in actions if a != "noop"]

    def _build_plan_context(self) -> str:
        """Build a rich plan-context string for the current step.

        Shows the current state, variable bindings, and available
        transitions with resolved argument values so the executor can
        see exactly what data will be passed.
        """
        label = self.current_label
        enabled = set(self._enabled_actions())
        outgoing = self.plan.transitions_from(label)
        lines = [f"Current state: {label}"]

        # Variable bindings
        if self.context:
            var_lines = [f"  {k} = {v!r}" for k, v in self.context.items() if not k.startswith("$__result__")]
            lines.append("Variables:\n" + "\n".join(var_lines))

        # Only show enabled transitions with resolved argument values
        lines.append("Available actions:")
        for t in outgoing:
            if t.action not in enabled:
                continue
            # Show raw arg names
            args_str = ", ".join(
                f"{a.name}" if isinstance(a, Var) else repr(a)
                for a in t.raw_args
            )
            line = f"  {t.action}({args_str}) -> {t.dst}"

            # Show what the variables resolve to in this context
            resolved_parts = []
            for a in t.raw_args:
                if isinstance(a, Var) and a.name in self.context:
                    val = self.context[a.name]
                    val_str = repr(val)
                    if len(val_str) > 80:
                        val_str = val_str[:77] + "..."
                    resolved_parts.append(f"{a.name}={val_str}")
            if resolved_parts:
                line += f"  [{', '.join(resolved_parts)}]"

            # Show guard condition if any
            if t.guard is not None:
                guard_str = str(t.guard)
                if len(guard_str) > 100:
                    guard_str = guard_str[:97] + "..."
                line += f"\n    guard: {guard_str}"

            lines.append(line)

        return "\n".join(lines)

    def __call__(self, message: Any) -> ToolCallPrediction:
        available = self._enabled_actions()
        plan_context = self._build_plan_context()
        prediction = self.executor(
            system_msg=message,
            available_actions=available,
            plan_context=plan_context,
        )
        return prediction


def _var_aware_parse_call(
    output: Any,
) -> tuple[str, tuple[Var | Val, ...]] | None:
    """Parse :class:`ToolCallPrediction` into ``(action, args)`` preserving
    ``Var`` references.
    """
    if not isinstance(output, ToolCallPrediction) or output.tool_name is None:
        return None
    args: list[Var | Val] = []
    logger.info(f"Chosen args: {output.tool_args}")
    for arg in output.tool_args or ():
        if isinstance(arg, str):
            tokens = _tokenize(arg)
            # Pure variable: exactly one ID token (e.g. "amount") then EOF.
            # Expressions like "amount + 1" produce multiple tokens and are
            # kept as literal Val strings.
            if len(tokens) == 2 and tokens[0].kind == "ID" and tokens[1].kind == "EOF":
                args.append(Var(tokens[0].value))
            else:
                args.append(arg)
        else:
            args.append(arg)
    return (output.tool_name, tuple(args))


def _error_signature(error: str | None) -> str:
    """Extract a stable signature from an error message for loop detection.

    Strips variable-specific details (state names, variable IDs, guards,
    transition paths) to detect when the planner is repeating the same
    structural mistake.
    """
    if not error:
        return ""
    # Normalize: remove generated IDs, state-specific names, attempt numbers
    sig = error.strip()
    # Remove Z3 variable suffixes like _4603590864
    sig = re.sub(r'_\d{5,}', '', sig)
    # Remove specific state names — allow hyphens and dots in names
    sig = re.sub(r"state '[\w._-]+'", "state '<S>'", sig)
    # Remove transition paths like "transition verify_owner -> check_flown"
    # Allow __invoke__ prefixes and hyphens in state names
    sig = re.sub(r"transition [\w._-]+ -> [\w._-]+", "transition <T>", sig)
    # Remove specific variable names in error context
    sig = re.sub(r"variable '[\w$.]+'", "variable '<V>'", sig)
    # Normalize guard expressions in parentheses (they change between attempts).
    # Use a balanced-paren approach: find "(guard: " and consume until the
    # matching close paren, handling nesting.
    sig = _normalize_guard(sig)
    # Take first 200 chars as signature
    return sig[:200]


def _normalize_guard(sig: str) -> str:
    """Replace ``(guard: ...)`` with ``(guard: <G>)``, handling nested parens.

    If parentheses are unbalanced (no matching close paren), falls back to
    replacing only up to end-of-line or next ``has no`` / ``missing`` to
    avoid swallowing the rest of the error message.
    """
    marker = "(guard: "
    result = []
    i = 0
    while i < len(sig):
        idx = sig.find(marker, i)
        if idx == -1:
            result.append(sig[i:])
            break
        result.append(sig[i:idx])
        # Try balanced-paren matching
        depth = 1
        j = idx + len(marker)
        while j < len(sig) and depth > 0:
            if sig[j] == "(":
                depth += 1
            elif sig[j] == ")":
                depth -= 1
            j += 1
        if depth == 0:
            # Found matching close paren
            result.append("(guard: <G>)")
            i = j
        else:
            # Unbalanced — don't swallow the rest of the string.
            # Just replace the "(guard: " marker and leave the rest.
            result.append("(guard: <G>) ")
            i = idx + len(marker)
    return "".join(result)


def _escalation_guidance(error: str, repeat_count: int) -> str:
    """Generate escalation guidance when the planner is stuck on the same error.

    Provides pattern-specific advice based on the error content, rather than
    generic guidance that doesn't help the LLM break out of the loop.
    """
    ordinal = f"{repeat_count}nd" if repeat_count == 2 else f"{repeat_count}rd" if repeat_count == 3 else f"{repeat_count}th"
    header = (
        f"\n\n## WARNING: You are repeating the same error"
        f"\nThis is the SAME error for the {ordinal} time in a row."
        "\nYour previous fix did NOT work. You MUST try a fundamentally different approach."
    )

    # Pattern-specific advice based on error content.
    # Match specific error phrases to avoid false triggers on state names or
    # expression contents that happen to contain words like "halted".
    if "no 'halted' branch" in error or "no 'accepted' branch" in error:
        advice = (
            "\n- INVOKE REQUIRES TWO TRANSITIONS from the SAME source state with the SAME action:"
            '\n  1. `{"src":"S", "action":"__invoke__X", ..., "invoke_outcome":"accepted", "dst":"A"}`'
            '\n  2. `{"src":"S", "action":"__invoke__X", ..., "invoke_outcome":"halted", "dst":"H"}`'
            "\n- Both transitions must have identical `src`, `action`, `args`, and `sub_plan_call`."
            "\n- You are MISSING the branch mentioned in the error. ADD it."
        )
    elif "sort mismatch" in error or "Type conflict" in error or "Type mismatch" in error:
        advice = (
            "\n- CHECK YOUR TYPES: review the available types list and data model schemas."
            "\n- Optional fields (like `str | None`) cannot be compared directly with "
            "`==` to a plain string."
            "\n- Use the exact type names from the available types list."
        )
    elif "Unexpected character" in error or "Unexpected token" in error:
        advice = (
            "\n- DSL SYNTAX: do NOT backslash-escape single quotes in JSON "
            "(write `'business'` not `\\'business\\'`)."
            "\n- All expressions must be on a single line."
            "\n- Simplify the expression — break complex logic into multiple states."
        )
    elif "unknown type" in error or "Unknown type" in error:
        advice = (
            "\n- USE ONLY AVAILABLE TYPES: check the types list in the prompt."
            "\n- Not all `list[X]` types exist — only the ones explicitly listed."
            "\n- Use `Reservation` for a single value, not `list[Reservation]`."
        )
    elif "infeasible" in error or "unsatisfiable" in error or "ensures" in error:
        advice = (
            "\n- VERIFICATION FAILURE: your plan logic is contradictory or too strong."
            "\n- If a guard is infeasible: the condition can never be true given prior "
            "guards. Simplify it or check that prior transitions establish the needed state."
            "\n- If ensures do not hold: your postcondition is too strong. Weaken it or "
            "add a missing intermediate step."
            "\n- Check that guards across arms of the same state are exhaustive and "
            "don't contradict each other."
        )
    else:
        advice = (
            "\n- Re-read the error and fix instructions carefully."
            "\n- Consider rewriting the failing section from scratch."
            "\n- If you keep failing on the same issue, restructure the plan "
            "to use a different approach."
        )

    return header + advice


def _plan_summary(plan: Plan) -> str:
    """Generate a concise human-readable plan summary for the executor prompt."""
    lines = [
        f"Initial state: {plan.initial_label}",
        f"Accepting states: {', '.join(sorted(plan.accepting))}",
        f"Halting states: {', '.join(sorted(plan.halting))}" if plan.halting else "Halting states: None",
        "Transitions:",
    ]
    for t in plan.transitions:
        args_str = ", ".join(
            f"{a.name}" if isinstance(a, Var) else (a.sexpr() if hasattr(a, 'sexpr') else repr(a))
            for a in t.args
        )
        guard_str = f" [when {t.guard.sexpr()}]" if not z3.is_true(t.guard) else ""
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
        decomposer: Decomposer | None = None,
        executor_lm: dspy.LM | None = None,
        planner_lm: dspy.LM | None = None,
        decomposer_lm: dspy.LM | None = None,
        tool_registry: ToolRegistry | None = None,
        plan_registry: PlanRegistry | None = None,
        policy: Callable[[str, str, tuple[Val, ...]], Ann] | None = None,
        specs: list[Spec] | None = None,
        policy_desc: str | None = None,
        verify: bool = True,
        use_decomposer: bool = False,
        unrolling_bound: int = 5,
        decompose_retries: int = 3,
        enable_time_travel: bool = False,
        max_rewinds: int = 3,
        max_replans: int = 1,
        verification_backend: str | None = None,
    ) -> None:
        self.plan = plan
        from soteria.settings import resolve_verifier_backend
        self.verification_backend = resolve_verifier_backend(verification_backend)
        self.executor = executor or Executor(lm=executor_lm)
        self.planner = planner or (Planner(tool_registry=tool_registry, plan_registry=plan_registry,
                                           policy_desc=policy_desc, lm=planner_lm) if planner_lm
                                   else Planner(tool_registry=tool_registry, plan_registry=plan_registry,
                                                policy_desc=policy_desc))
        if decomposer is not None:
            self.decomposer = decomposer
        elif use_decomposer:
            self.decomposer = Decomposer(
                tool_registry=tool_registry, plan_registry=plan_registry,
                policy_desc=policy_desc, lm=decomposer_lm,
            )
        else:
            self.decomposer = None
        self.decompose_retries = decompose_retries
        self.tool_registry = tool_registry or ToolRegistry()
        self.plan_registry = plan_registry or PlanRegistry()
        self.policy = policy
        self.specs = specs if specs is not None else []
        self.verify = verify
        self.unrolling_bound = unrolling_bound
        self.plan_save_path = None
        self._plan_cache: dict[str, list[dict[str, str]]] = None
        self._telemetry: Telemetry = Telemetry()
        self._planner_attempts = 0
        self._last_compiled_plan: dict | None = None
        self._last_plan_result: Any = None
        self._best_compiled_plan: dict | None = None
        self._best_plan_score: int = -1  # number of verified specs
        self._best_partial_result = None
        # TimeTravel state
        self.enable_time_travel = enable_time_travel
        self.max_rewinds = max_rewinds
        self.max_replans = max_replans
        self._tt_reset()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset the agent loop for a fresh start.

        Clears planner and executor conversation history, cached plan,
        LM history, and telemetry so this instance can be reused for a
        new task without leaking memory across iterations.
        """
        self.plan = None
        self._telemetry = Telemetry()
        self._best_compiled_plan = None
        self._best_plan_score = -1
        self._best_partial_result = None
        self._last_compiled_plan = None
        self._last_plan_result = None
        # Clear executor conversation history
        self.executor.trace = dspy.History(messages=[])
        # Clear planner turn history
        self.planner.prev_turns = dspy.History(messages=[])
        self.plan_registry.reset()
        # Reset the global Z3 solver to reclaim memory between tasks
        from soteria.utils.compile import reset_solver
        reset_solver()
        # Clear decomposer history
        if self.decomposer is not None:
            self.decomposer.prev_turns = dspy.History(messages=[])
        # Reset TimeTravel state
        self._tt_reset()
        # Clear LM history to prevent unbounded memory growth.
        lms = [_get_lm(self.executor), _get_lm(self.planner)]
        if self.decomposer is not None:
            lms.append(_get_lm(self.decomposer))
        for lm in lms:
            if lm is not None and hasattr(lm, 'history'):
                lm.history.clear()

    def save_plan_json_to(self, path: str | Path):
        self.plan_save_path = Path(path)
        if not self.plan_save_path.exists():
            import os
            os.makedirs(self.plan_save_path.parent, exist_ok=True)
            with open(self.plan_save_path, "w") as f:
                json.dump({}, f)
        with open(self.plan_save_path) as f:
            self._plan_cache = json.load(f)

    def run(
        self,
        task: str,
        user_context: ConcreteState | None = None,
        max_steps: int = 100,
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
            On success (accepting state), ``success=True``.
            On failure (halting state, repeated errors, or step limit
            exceeded), ``success=False`` with the accumulated trace
            preserved for post-hoc analysis.

        Raises
        ------
        ValueError
            If no plan is provided and no Planner is configured.
        VerificationError
            If plan generation or verification fails after all retries.
        """
        self._telemetry = Telemetry()

        if not self.plan:
            plans = self.make_plan(task)
            plan = plans["main"] if isinstance(plans, dict) else plans
        else:
            plan = self.plan
            if self.verify:
                verify_plan(
                    plan, specs=self.specs,
                    backend=self.verification_backend,
                    tool_registry=self.tool_registry,
                )

        if plan is None:
            raise VerificationError("No verified plan feasible for execution.", spec="Verification")

        # Build enriched prompt with plan structure and specs.
        preamble_parts: list[str] = [f"Plan:\n{_plan_summary(plan)}"]
        if self.specs:
            preamble_parts.append(
                "Specifications:\n" + "\n".join(f"- {s}" for s in self.specs)
            )
        preamble_parts.append(f"Task: {task}")
        enriched_task = "\n\n".join(preamble_parts)

        initial_sigma = dict(plan.concrete_initial_ctx)
        initial_sigma.update(user_context or {})
        agent = _ExecutorAgent(self.executor, plan, plan.initial_label, initial_sigma)

        def _enabled_actions_at(label: str) -> list[str]:
            return pgas.enabled_actions(label, agent.context)

        pgas = PGAS(
            plan=plan,
            policy=self.policy or (lambda _l, _f, _a: Auto()),
            parse_call=_var_aware_parse_call,
            eval_action=self.tool_registry.eval_action,
            err_tool_call=lambda f, args, reason: (
                f"Error calling {f}({args}): {reason}. "
                f"Available actions at current state: "
                f"{', '.join(_enabled_actions_at(agent.current_label))}. "
                f"Plan variables: {', '.join(f'{k}' for k in agent.context)}. "
                f"Please choose from the available actions."
            ),
            err_guard=lambda f, val: (
                f"Postcondition violated for {f}: result={val}"
            ),
            continue_prompt=lambda label, sigma: (
                f"Continue from state '{label}'. "
                f"Available actions: {', '.join(_enabled_actions_at(label))}. "
                f"Variables: {sigma}. "
                f"You *must* choose an available action to proceed."
            ),
            tool_registry=self.tool_registry,
            agent_output_hook=lambda output: logger.info(f"[Executor] {output.text}"),
            plan_registry=self.plan_registry,
        )
        agent._pgas = pgas

        config = pgas.initial_config(agent, user_context or {}, enriched_task)

        executor_lm = _get_lm(self.executor)

        # TimeTravel: precompute rewind safety and set up WRITE caching
        if self.enable_time_travel:
            self._tt_downstream_writes = self._tt_precompute_rewind_safety(plan)
            # Replace eval_action with caching wrapper
            pgas.eval_action = self._tt_cached_eval_action

        error_counts: dict[str, int] = {}
        max_repeated_errors = 2

        # Step loop with label tracking between the PGAS and the executor.
        for step_idx in range(max_steps):
            if pgas.is_accepting(config):
                return AgentResult(
                    success=True,
                    final_config=config,
                    halt=None,
                    trace=config.trace,
                    output_history=config.output_history,
                    telemetry=self._telemetry,
                )
            if pgas.is_halting(config):
                return AgentResult(
                    success=False,
                    final_config=config,
                    halt=None,
                    trace=config.trace,
                    output_history=config.output_history,
                    telemetry=self._telemetry,
                )

            # TimeTravel: snapshot before each step (when no pending action)
            if self.enable_time_travel and config.plan_id.pending is None:
                snap = Snapshot(
                    label=config.plan_id.label,
                    context=dict(config.plan_id.context),
                    input_queue=list(config.input_queue),
                    output_history=list(config.output_history),
                    trace_len=len(config.trace),
                    executor_history_len=len(agent.executor.trace.messages),
                    step_index=step_idx,
                )
                self._tt_snapshots.append(snap)
                # Prune old snapshots to prevent unbounded memory growth
                _MAX_TT_SNAPSHOTS = 50
                if len(self._tt_snapshots) > _MAX_TT_SNAPSHOTS:
                    self._tt_snapshots = self._tt_snapshots[-_MAX_TT_SNAPSHOTS:]
                if self._tt_initial_snapshot is None:
                    self._tt_initial_snapshot = snap

            exec_hist_start = len(executor_lm.history) if executor_lm else 0
            step_timer = Timer()
            result = pgas.step(config)
            step_timer.stop()
            self._telemetry.executor_step_times_s.append(step_timer.elapsed)

            inp, out = _sum_usage(executor_lm, exec_hist_start)
            self._telemetry.executor_input_tokens += inp
            self._telemetry.executor_output_tokens += out

            if isinstance(result, Halt):
                return AgentResult(
                    success=False,
                    final_config=None,
                    halt=result,
                    trace=result.trace,
                    output_history=config.output_history,
                    telemetry=self._telemetry,
                )

            config = result

            # TimeTravel: if the last eval_action returned a cached result,
            # patch the trace event with cached_from so effective_trace()
            # resolves it to the original execution.
            if (self.enable_time_travel
                    and self._tt_pending_cached_from is not None
                    and config.trace):
                original_ev = self._tt_pending_cached_from
                self._tt_pending_cached_from = None
                last_ev = config.trace[-1]
                if last_ev.rule == Rule.CALL and last_ev.cached_from is None:
                    # Replace with a copy that has cached_from set
                    patched = TraceEvent(
                        rule=last_ev.rule, src_label=last_ev.src_label,
                        dst_label=last_ev.dst_label, action=last_ev.action,
                        args=last_ev.args, result=last_ev.result,
                        error=last_ev.error, provenance=last_ev.provenance,
                        input_vars=last_ev.input_vars,
                        cached_from=original_ev,
                    )
                    config.trace[-1] = patched

            # Keep the executor agent in sync with the plan state.
            agent.current_label = config.plan_id.label
            agent.context = config.plan_id.context

            # Repeated error detection → Tier 1 rewind → Tier 2 replan → abort
            if config.trace and config.trace[-1].error is not None:
                last_error = config.trace[-1].error
                error_counts[last_error] = error_counts.get(last_error, 0) + 1
                if error_counts[last_error] > max_repeated_errors:
                    # Tier 1: Rewind (LLM-guided target selection)
                    if (self.enable_time_travel
                            and self._tt_rewind_count < self.max_rewinds):
                        targets = self._tt_find_all_safe_targets(config)
                        logger.debug(
                            f"[TimeTravel] Rewind candidates "
                            f"({len(targets)}/{len(self._tt_snapshots)} snapshots safe):"
                        )
                        for i, snap in enumerate(targets):
                            desc = self._tt_describe_snapshot(snap, config)
                            ctx_keys = list(snap.context.keys())
                            logger.debug(
                                f"  [{i}] state={desc}, "
                                f"step={snap.step_index}, "
                                f"vars={ctx_keys}"
                            )
                        if not targets:
                            logger.debug(
                                "[TimeTravel] No safe rewind targets — "
                                "all snapshots have downstream WRITEs"
                            )
                        if targets:
                            target = self._tt_ask_rewind_target(
                                targets, config, last_error, agent)
                            if target is not None:
                                config = self._tt_rewind_to(
                                    target, config, last_error, agent)
                                error_counts.clear()
                                continue
                            # LLM chose __give_up__ → fall through to Tier 2

                    # Tier 2: Incremental replan
                    if (self.enable_time_travel
                            and self.planner is not None
                            and self._tt_replan_count < self.max_replans
                            and self._tt_initial_snapshot is not None):
                        replan_result = self._tt_replan_with_failure(
                            task, last_error, config, pgas)
                        if replan_result is not None:
                            plan, pgas, config, agent = replan_result
                            self._tt_rewind_count = 0
                            self._tt_snapshots.clear()
                            self._tt_write_cache.clear()
                            self._tt_tried_rewind_targets.clear()
                            self._tt_downstream_writes = (
                                self._tt_precompute_rewind_safety(plan))
                            error_counts.clear()
                            continue

                    logger.error(
                        f"Repeated error ({error_counts[last_error]}x): "
                        f"{last_error}"
                    )
                    return AgentResult(
                        success=False,
                        final_config=config,
                        halt=None,
                        trace=config.trace,
                        output_history=config.output_history,
                        telemetry=self._telemetry,
                    )

        logger.error(
            f"Agent loop exceeded {max_steps} steps without reaching "
            f"a terminal state (current: {config.plan_id.label!r})"
        )
        return AgentResult(
            success=False,
            final_config=config,
            halt=None,
            trace=config.trace,
            output_history=config.output_history,
            telemetry=self._telemetry,
        )
    
    # ------------------------------------------------------------------
    # TimeTravel: rewind + replan helpers
    # ------------------------------------------------------------------

    def _tt_reset(self) -> None:
        """Reset TimeTravel state for a fresh execution."""
        self._tt_snapshots: list[Snapshot] = []
        self._tt_rewind_count: int = 0
        self._tt_replan_count: int = 0
        self._tt_downstream_writes: dict[str, set[str]] = {}
        self._tt_debug_trace: list[TraceEvent] = []
        self._tt_write_cache: list[tuple[str, tuple, Val, TraceEvent]] = []
        self._tt_reference_plan: Plan | None = None
        self._tt_tried_rewind_targets: list[str] = []
        self._tt_initial_snapshot: Snapshot | None = None
        self._tt_pending_cached_from: TraceEvent | None = None

    def _tt_precompute_rewind_safety(self, plan: Plan) -> dict[str, set[str]]:
        """For each state S, compute which downstream WRITE actions' inputs
        are value-flow connected to S's transition outputs.

        Returns ``{state_label: set of connected WRITE action names}``.
        A state S is a safe rewind target when none of its connected
        WRITEs have actually been executed.
        """
        from soteria.verify.language.pgraph import _free_vars
        write_actions = self.tool_registry.write_actions
        result: dict[str, set[str]] = {}

        for state in plan.states:
            produced: set[str] = set()
            for t in plan.transitions_from(state):
                produced.update(t.update.keys())

            tainted = set(produced)
            visited: set[str] = set()
            queue = [t.dst for t in plan.transitions_from(state)]
            connected: set[str] = set()

            while queue:
                curr = queue.pop(0)
                if curr in visited:
                    continue
                visited.add(curr)
                for t in plan.transitions_from(curr):
                    # Collect variable references from compiled args:
                    # Var instances contribute their name; z3.ExprRef
                    # arguments may reference plan variables via
                    # _free_vars (e.g., expression args like `x + 1`).
                    arg_vars: set[str] = set()
                    for a in t.args:
                        if isinstance(a, Var):
                            arg_vars.add(a.name)
                        elif isinstance(a, z3.ExprRef):
                            arg_vars.update(_free_vars(a))
                    if arg_vars & tainted and t.action in write_actions:
                        connected.add(t.action)
                    for var, expr in t.update.items():
                        expr_vars = _free_vars(expr) if isinstance(expr, z3.ExprRef) else set()
                        if expr_vars & tainted:
                            tainted.add(var)
                    if t.dst not in visited:
                        queue.append(t.dst)

            result[state] = connected
        return result

    def _tt_find_all_safe_targets(self, config: SystemConfig) -> list[Snapshot]:
        """All snapshots whose state is safe to rewind to, most-recent-first.

        Safe = no executed WRITE downstream is value-flow connected
        to this state's outputs.  Deduplicated by state label (keeps
        the most recent snapshot per unique label).

        The snapshot at the failing state itself is excluded — rewinding
        there would retry with identical context and hit the same error.
        The rewind must go to an earlier state where a different decision
        can be made.
        """
        # Identify the state where the failure occurred.  Use the current
        # plan label when the last trace event carries an error — this
        # covers all error-producing rules (EXEC_FAIL, INVOKE_GUARDRAIL,
        # CALL_REJECTED, LLM_EVAL_FAIL), not just EXEC_FAIL.
        failing_label: str | None = None
        if config.trace and config.trace[-1].error is not None:
            failing_label = config.plan_id.label

        executed_writes: set[str] = set()
        for ev in config.trace:
            if ev.rule == Rule.CALL and ev.action in self.tool_registry.write_actions:
                executed_writes.add(ev.action)

        targets: list[Snapshot] = []
        seen_labels: set[str] = set()
        for snap in reversed(self._tt_snapshots):
            if snap.label in seen_labels:
                continue
            if snap.label == failing_label:
                # Skip the failing state — rewinding there retries with
                # the same context and will hit the same error.
                seen_labels.add(snap.label)
                continue
            connected = self._tt_downstream_writes.get(snap.label, set())
            if not (connected & executed_writes):
                targets.append(snap)
                seen_labels.add(snap.label)
        return targets

    def _tt_describe_snapshot(
        self, snap: Snapshot, config: SystemConfig
    ) -> str:
        """Describe what happened at a snapshot's state for the LLM."""
        # Find the first action that fired from this state after the snapshot
        for ev in config.trace[snap.trace_len:]:
            if ev.src_label == snap.label and ev.rule in (Rule.CALL, Rule.LLM_EVAL):
                return f"'{snap.label}' -- where you called {ev.action}"
        return f"'{snap.label}'"

    def _tt_diagnose_error(
        self, config: SystemConfig, error: str
    ) -> tuple[str, str, list[str]]:
        """Extract structured diagnosis from the failing trace.

        Uses trace provenance to identify which arguments caused the
        error and which plan variables (and the states where they were
        set) contributed to those arguments.

        Returns (failed_action, bad_args_summary, provenance_chain).
        provenance_chain is a list of human-readable lines tracing
        each argument back to the state/action that produced it.
        """
        # Find the most recent trace event with this error (covers
        # EXEC_FAIL, INVOKE_GUARDRAIL, CALL_REJECTED, LLM_EVAL_FAIL).
        fail_ev: TraceEvent | None = None
        for ev in reversed(config.trace):
            if ev.error == error:
                fail_ev = ev
                break

        if fail_ev is None:
            return "unknown", "(unknown)", []

        failed_action = fail_ev.action or "unknown"

        # Format arguments with parameter names
        bad_args: list[tuple[str, str]] = []
        tool_def = self.tool_registry.defs.get(fail_ev.action)
        if fail_ev.args:
            for i, arg in enumerate(fail_ev.args):
                pname = tool_def.parameters[i].name if (tool_def and i < len(tool_def.parameters)) else f"arg{i}"
                val = repr(arg)
                bad_args.append((pname, val if len(val) < 80 else val[:77] + "..."))
        args_summary = ", ".join(f"{k}={v}" for k, v in bad_args) if bad_args else "(unknown)"

        # Trace provenance: for each argument, find where the variable
        # was last set by walking the trace backwards
        provenance: list[str] = []
        for param_idx, var_names in enumerate(fail_ev.input_vars or ()):
            pname = tool_def.parameters[param_idx].name if (tool_def and param_idx < len(tool_def.parameters)) else f"arg{param_idx}"
            for vname in var_names:
                # Find the most recent event that defined this variable
                for ev in reversed(config.trace):
                    if ev.provenance and vname in ev.provenance:
                        if ev.rule == Rule.LLM_EVAL:
                            provenance.append(
                                f"  {pname} <- variable '{vname}' was set by "
                                f"llm_eval at state '{ev.src_label}'"
                            )
                        elif ev.rule == Rule.CALL:
                            provenance.append(
                                f"  {pname} <- variable '{vname}' was set by "
                                f"'{ev.action}' at state '{ev.src_label}'"
                            )
                        else:
                            provenance.append(
                                f"  {pname} <- variable '{vname}' was set at "
                                f"state '{ev.src_label}'"
                            )
                        break

        return failed_action, args_summary, provenance

    def _tt_suggest_rewind(
        self, targets: list[Snapshot], config: SystemConfig,
        provenance: list[str]
    ) -> dict[str, str]:
        """For each rewind target, explain why rewinding there might help.

        Uses the provenance chain to identify which targets produced
        variables that contributed to the failure.

        Returns {label: suggestion_string}.
        """
        # Collect state labels mentioned in provenance as likely culprits
        provenance_states: set[str] = set()
        for line in provenance:
            for snap in targets:
                if f"'{snap.label}'" in line:
                    provenance_states.add(snap.label)

        suggestions: dict[str, str] = {}
        for snap in targets:
            if snap.label in provenance_states:
                # This state directly produced a variable used in the failed call
                suggestions[snap.label] = "produced a value used in the failed call (from provenance)"
            else:
                # Describe what happened at this state generically
                for ev in config.trace[snap.trace_len:]:
                    if ev.src_label == snap.label:
                        if ev.rule == Rule.LLM_EVAL:
                            suggestions[snap.label] = "llm_eval decided values here"
                            break
                        elif ev.rule == Rule.CALL:
                            suggestions[snap.label] = f"called '{ev.action}' here"
                            break
                if snap.label not in suggestions:
                    suggestions[snap.label] = "earlier decision point"
        return suggestions

    def _tt_ask_rewind_target(
        self,
        targets: list[Snapshot],
        config: SystemConfig,
        error: str,
        agent: _ExecutorAgent,
    ) -> Snapshot | None:
        """Present safe rewind targets to the executor LLM and let it choose.

        Returns the chosen Snapshot, or ``None`` if the LLM chooses to
        give up (escalate to Tier 2 replan).
        """
        failed_action, args_summary, provenance = self._tt_diagnose_error(config, error)
        suggestions = self._tt_suggest_rewind(targets, config, provenance)

        failure_summary = self._tt_build_failure_summary(
            config, self._tt_snapshots[0] if self._tt_snapshots else
            self._tt_initial_snapshot or targets[-1])

        provenance_section = "\n".join(provenance) if provenance else "(could not trace argument provenance)"

        # Identify the recommended target from provenance
        recommended: str | None = None
        for snap in targets:
            if suggestions.get(snap.label, "").startswith("produced a value"):
                recommended = snap.label
                break

        # Build choice list with annotations
        choices: list[str] = []
        for i, snap in enumerate(targets):
            desc = self._tt_describe_snapshot(snap, config)
            parts = [f"  ({i + 1}) {desc}"]
            suggestion = suggestions.get(snap.label, "")
            if suggestion:
                parts.append(f"       reason: {suggestion}")
            if snap.label == recommended:
                parts.append("       ** RECOMMENDED: provenance traces the bad value to this state **")
            if snap.label in self._tt_tried_rewind_targets:
                parts.append("       [ALREADY TRIED — pick a different state]")
            choices.append("\n".join(parts))
        choices.append(f"  ({len(targets) + 1}) __give_up__ -- escalate to plan fix")

        # Build the "already tried" warning
        tried_warning = ""
        if self._tt_tried_rewind_targets:
            tried_warning = (
                f"\n## Previous rewind attempts (FAILED — do NOT pick these again)\n"
                f"You already rewound to: {', '.join(self._tt_tried_rewind_targets)}. "
                f"Those attempts did not fix the error. You MUST pick a DIFFERENT, "
                f"EARLIER state this time — go further back to where the root cause "
                f"value was originally decided.\n"
            )

        choice_msg = (
            f"[TimeTravel] The action '{failed_action}' failed.\n\n"
            f"## Error\n{error}\n\n"
            f"## Failed call\n{failed_action}({args_summary})\n\n"
            f"## Argument provenance (where each argument value came from)\n"
            f"{provenance_section}\n\n"
            f"The provenance shows which state produced each argument. "
            f"You should rewind to the state that produced the BAD argument, "
            f"not just the closest state.\n"
            f"{tried_warning}\n"
            f"## Execution history\n{failure_summary}\n\n"
            f"## Rewind targets\n"
            + "\n".join(choices)
            + "\n\nPick the state where the BAD VALUE was decided. "
            f"Reply with the state name as your tool_name."
        )

        # Exclude already-tried targets from available actions to force a
        # different choice.  If all targets have been tried, allow them
        # again (last resort before giving up).
        untried = [s for s in targets if s.label not in self._tt_tried_rewind_targets]
        available_targets = untried if untried else targets
        action_names = [snap.label for snap in available_targets] + ["__give_up__"]
        prediction = agent.executor(
            system_msg=choice_msg,
            available_actions=action_names,
            plan_context=agent._build_plan_context(),
        )

        chosen = prediction.tool_name.strip() if prediction.tool_name else None
        logger.info(f"[TimeTravel] LLM chose rewind target: {chosen}")

        if chosen == "__give_up__" or chosen is None:
            return None

        for snap in targets:
            if snap.label == chosen:
                return snap

        # Invalid choice — fall back to most recent untried target, or
        # most recent overall if all have been tried.
        fallback = available_targets[0] if available_targets else (
            targets[0] if targets else None)
        logger.warning(
            f"[TimeTravel] LLM chose invalid target '{chosen}', "
            f"falling back to: '{fallback.label if fallback else None}'"
        )
        return fallback

    def _tt_build_failure_summary(self, config: SystemConfig, snapshot: Snapshot) -> str:
        """Summarize what the executor tried and why it failed."""
        lines = []
        for ev in config.trace[snapshot.trace_len:]:
            if ev.rule == Rule.CALL and ev.action:
                lines.append(
                    f"- Called {ev.action}(...) at '{ev.src_label}' -> '{ev.dst_label}'"
                )
            elif ev.rule == Rule.EXEC_FAIL and ev.action:
                args_str = ", ".join(repr(a) for a in (ev.args or ()))
                lines.append(f"- FAILED: {ev.action}({args_str}) error: {ev.error}")
            elif ev.error is not None and ev.action:
                # Other error rules (INVOKE_GUARDRAIL, CALL_REJECTED, etc.)
                lines.append(f"- BLOCKED: {ev.action} ({ev.rule.value}): {ev.error}")
            elif ev.rule == Rule.LLM_EVAL:
                lines.append(f"- LLM eval at '{ev.src_label}' -> '{ev.dst_label}'")
            elif ev.rule == Rule.LLM_EVAL_FAIL:
                lines.append(f"- LLM eval FAILED at '{ev.src_label}': {ev.error}")
        return "\n".join(lines) or "(no actions recorded)"

    def _tt_rewind_to(
        self,
        snapshot: Snapshot,
        config: SystemConfig,
        error: str,
        agent: _ExecutorAgent,
    ) -> SystemConfig:
        """Restore config from snapshot, cache completed WRITEs for replay,
        inject failure summary so LLM avoids repeating the same mistake.

        The main trace is truncated to the snapshot point.  On replay,
        cached WRITEs produce events with ``cached_from`` pointing to
        the original event, so ``effective_trace()`` produces a clean
        linear trace indistinguishable from a non-rewound execution.
        """
        self._tt_rewind_count += 1
        self._tt_tried_rewind_targets.append(snapshot.label)
        failure_summary = self._tt_build_failure_summary(config, snapshot)

        # Preserve full history for debugging
        self._tt_debug_trace.extend(config.trace[snapshot.trace_len:])
        self._tt_debug_trace.append(TraceEvent(
            rule=Rule.REWIND, src_label=config.plan_id.label,
            dst_label=snapshot.label, error=f"Rewound due to: {error}",
        ))

        # Cache completed WRITEs for replay
        write_actions = self.tool_registry.write_actions
        for ev in config.trace[snapshot.trace_len:]:
            if ev.rule == Rule.CALL and ev.action in write_actions:
                self._tt_write_cache.append((ev.action, ev.args, ev.result, ev))

        # Truncate main trace to snapshot point
        trace = config.trace[:snapshot.trace_len]

        # Truncate executor conversation history (History is frozen, so
        # replace the entire object rather than mutating .messages).
        agent.executor.trace = dspy.History(
            messages=agent.executor.trace.messages[:snapshot.executor_history_len]
        )
        agent.current_label = snapshot.label
        agent.context = dict(snapshot.context)

        # Prune snapshots at or after target
        self._tt_snapshots = [
            s for s in self._tt_snapshots if s.step_index < snapshot.step_index
        ]

        rewind_msg = (
            f"[TimeTravel] Your previous approach failed and execution has been "
            f"rewound to state '{snapshot.label}'.\n\n"
            f"## What you tried (and failed)\n{failure_summary}\n\n"
            f"## Root cause\n{error}\n\n"
            f"## Instructions\n"
            f"You must take a DIFFERENT approach this time. "
            f"Do NOT repeat the same choices that led to the failure above."
        )

        logger.info(
            f"[TimeTravel] Rewind #{self._tt_rewind_count} to state "
            f"'{snapshot.label}' (step {snapshot.step_index}) due to: {error}"
        )

        return SystemConfig(
            agent=config.agent,
            plan_id=PlanID(
                label=snapshot.label,
                context=dict(snapshot.context),
                pending=None,
            ),
            input_queue=[rewind_msg],
            output_history=list(snapshot.output_history),
            trace=trace,
        )

    def _tt_cached_eval_action(
        self, action: str, args: tuple[Val, ...]
    ) -> tuple[Val | None, str | None]:
        """Wrapper around ``tool_registry.eval_action`` that returns cached
        results for WRITEs that already executed before a rewind.

        When a cache hit occurs, the original ``TraceEvent`` is stashed in
        ``self._tt_pending_cached_from`` so the caller can tag the resulting
        trace event with ``cached_from`` after PGAS creates it.
        """
        self._tt_pending_cached_from = None
        for i, (ca, _cargs, cresult, original_ev) in enumerate(self._tt_write_cache):
            if ca == action and _cargs == args:
                self._tt_write_cache.pop(i)
                logger.info(f"[TimeTravel] Returning cached result for {action}")
                self._tt_pending_cached_from = original_ev
                return cresult, None
        return self.tool_registry.eval_action(action, args)

    def _tt_replan_with_failure(
        self, task: str, error: str, config: SystemConfig,
        old_pgas: PGAS,
    ) -> tuple[Plan, PGAS, SystemConfig, _ExecutorAgent] | None:
        """Fix the current plan and resume execution from the start.

        Instead of generating a completely new plan (which loses typing
        context and variable bindings), this gives the planner the
        current plan DSL and asks it to fix the specific issue.  The
        fixed plan is recompiled and execution restarts from the initial
        snapshot — cached WRITEs are replayed automatically by the
        TimeTravel eval_action wrapper.

        We restart from the initial snapshot (not an intermediate one)
        because the fix may modify any state in the plan (e.g. adding
        ensures clauses to an early llm_eval).  Starting from the
        beginning ensures the fixed plan runs through all its states
        with consistent typing context and variable bindings.
        """
        self._tt_replan_count += 1
        assert self._tt_initial_snapshot is not None

        current_plan_dsl = old_pgas.plan.source
        if not current_plan_dsl:
            logger.warning("[TimeTravel] No plan DSL source available for fixing")
            return None

        failure_summary = self._tt_build_failure_summary(
            config, self._tt_initial_snapshot)

        _, args_summary, provenance = self._tt_diagnose_error(config, error)
        provenance_text = "\n".join(provenance) if provenance else "(could not trace argument provenance)"

        fix_feedback = (
            f"\n\nThe plan failed at RUNTIME and needs to be FIXED.\n\n"
            f"## Runtime error\n{error}\n\n"
            f"## Failed call arguments\n{args_summary}\n\n"
            f"## Argument provenance\n{provenance_text}\n\n"
            f"## Execution trace\n{failure_summary}\n\n"
            f"## Current plan\n```\n{current_plan_dsl}\n```\n\n"
            f"## Instructions\n"
            f"Fix the plan above to avoid the runtime error. Keep the "
            f"plan structure (states, inputs, variables) the same where "
            f"possible — only modify what's needed to fix the error.\n"
            f"Common fixes:\n"
            f"- Add stronger `ensures` and `hint` clauses in `llm_eval` blocks to "
            f"validate values before they reach tool calls\n"
            f"- Add guard conditions that check preconditions before "
            f"calling tools\n"
            f"- Split a state to add an intermediate validation step\n"
            f"Do NOT change the plan inputs or remove working states. "
            f"Output the complete fixed plan."
        )

        logger.info(f"[TimeTravel] Plan fix #{self._tt_replan_count}: {error}")

        # Set reference plan so verification checks structural compatibility
        self._tt_reference_plan = old_pgas.plan
        try:
            self.plan = None
            plans = self.make_plan(task=task + fix_feedback, num_retries=3)
            new_plan = plans.get("main") or next(iter(plans.values()))
        except Exception as exc:
            logger.warning(f"[TimeTravel] Plan fix failed: {exc}")
            return None
        finally:
            self._tt_reference_plan = None

        # Resume from the initial snapshot.  The fixed plan preserves
        # the same input signature, so the initial context is consistent.
        snapshot = self._tt_initial_snapshot
        logger.info(
            f"[TimeTravel] Resuming fixed plan from initial state "
            f"'{snapshot.label}' (step {snapshot.step_index})"
        )

        new_agent = _ExecutorAgent(
            self.executor, new_plan, snapshot.label,
            dict(snapshot.context),
        )

        new_pgas = PGAS(
            plan=new_plan,
            policy=old_pgas.policy,
            parse_call=old_pgas.parse_call,
            eval_action=self._tt_cached_eval_action,
            err_tool_call=old_pgas.err_tool_call,
            err_guard=old_pgas.err_guard,
            continue_prompt=old_pgas.continue_prompt,
            tool_registry=self.tool_registry,
            agent_output_hook=old_pgas.agent_output_hook,
            plan_registry=self.plan_registry,
        )
        new_agent._pgas = new_pgas

        new_config = new_pgas.initial_config(
            new_agent, snapshot.context,
            f"[Plan fixed] Task: {task}",
        )

        return new_plan, new_pgas, new_config, new_agent

    def _save_plan_json(self, prompt: str, plan_result: PlannerResult, verifier_msg: str | None = None, kind: str | None = None, attempt: int = 0) -> None:
        """Append the generated plan to the specified file path, if configured.

        Uses a unified 'attempts' list that preserves attempt order for accurate
        pass@k computation. Also maintains legacy 'successes'/'failures' lists
        for backward compatibility.

        Format:
        {
            "attempts": [
                {"prompt": "...", "plan": "...", "attempt": 0, "success": true},
                {"prompt": "...", "plan": "...", "attempt": 1, "success": false, "kind": "...", "verdict": "..."},
                ...
            ],
            # "kind" and "verdict" are only present for failed attempts.
            "successes": [...],  # legacy format
            "failures": [...]    # legacy format
        }
        """
        if self._plan_cache is None:
            return
        if "attempts" not in self._plan_cache:
            self._plan_cache["attempts"] = []
        if "successes" not in self._plan_cache:
            self._plan_cache["successes"] = []
        if "failures" not in self._plan_cache:
            self._plan_cache["failures"] = []

        is_success = verifier_msg is None

        # Save to unified attempts list (preserves order for pass@k)
        attempt_entry = {
            "prompt": prompt,
            "plan": plan_result.plan_str,
            "attempt": attempt,
            "success": is_success,
        }
        if not is_success:
            attempt_entry["kind"] = kind
            attempt_entry["verdict"] = verifier_msg
        self._plan_cache["attempts"].append(attempt_entry)

        # Also save to legacy format for backward compatibility
        if is_success:
            # Use SHA-256 for stable hashing across processes (Python's hash() is randomized)
            import hashlib
            curr_hash = hashlib.sha256(plan_result.plan_str.encode()).hexdigest()
            for entry in self._plan_cache["successes"]:
                if entry.get("hash") == curr_hash:
                    logger.info("Plan JSON already exists in cache, skipping legacy save.")
                    break
            else:
                self._plan_cache["__last_success__"] = plan_result.plan_str
                self._plan_cache["successes"].append({
                    "prompt": prompt,
                    "plan": plan_result.plan_str,
                    "hash": curr_hash,
                })
        else:
            self._plan_cache["failures"].append({
                "prompt": prompt,
                "plan": plan_result.plan_str,
                "verdict": verifier_msg,
                "kind": kind
            })

        with open(self.plan_save_path, "w") as f:
            json.dump(self._plan_cache, f, indent=2)

    @property
    def telemetry(self) -> Telemetry:
        return self._telemetry

    def make_plan(
        self, task: str, num_retries: int = 5, check_main: bool = True,
        trajectory_replay=None,
    ) -> dict[str, Plan]:
        """Return the plan, generating one via the Planner if needed."""
        if self.plan is not None:
            return self.plan

        if self.planner is None:
            raise ValueError(
                "No plan provided and no Planner configured. "
                "Supply either a Plan or a Planner to generate one."
            )

        # Phase 1: Decompose task into a blueprint (if decomposer available)
        blueprint: Blueprint | None = None
        if self.decomposer is not None:
            dec_lm = _get_lm(self.decomposer)
            dec_hist_start = len(dec_lm.history) if dec_lm else 0
            dec_timer = Timer()
            decompose_feedback = ""
            d_attempt = 0
            for d_attempt in range(self.decompose_retries):
                d_result = self.decomposer(task, feedback=decompose_feedback)
                if d_result.ok:
                    blueprint = d_result.blueprint
                    # Log a human-readable summary of the blueprint
                    step_lines = []
                    for i, sg in enumerate(blueprint.sub_goals, 1):
                        tag = f"reuse:{','.join(sg.sub_plan_names)}" if sg.strategy == "reuse" and sg.sub_plan_names else "fresh"
                        step_lines.append(f"  {i}. [{tag}] {sg.description}")
                    summary = "\n".join(step_lines)
                    logger.info(
                        f"[Decomposer] Blueprint ready ({len(blueprint.sub_goals)} sub-goals):\n"
                        f"  Task: {blueprint.task_summary}\n"
                        f"{summary}"
                    )
                    break
                decompose_feedback = f"Decomposition failed: {d_result.error}"
                logger.warning(
                    f"Decomposition failed (attempt {d_attempt + 1}/{self.decompose_retries}): "
                    f"{d_result.error}"
                )
            # Record decomposer telemetry
            dec_timer.stop()
            self._telemetry.decomposer_time_s = dec_timer.elapsed
            self._telemetry.decomposer_attempts = d_attempt + 1
            dec_inp, dec_out = _sum_usage(dec_lm, dec_hist_start)
            self._telemetry.decomposer_input_tokens = dec_inp
            self._telemetry.decomposer_output_tokens = dec_out
            if blueprint is None:
                logger.warning("Decomposition failed on all attempts; falling back to direct planning.")

        # Phase 2: Plan (existing loop, enriched with blueprint)
        enriched_task = task
        if blueprint is not None:
            enriched_task = task + "\n\n" + format_for_planner(blueprint)
        self.planner.set_task(enriched_task)
        planning_task = task  # kept for plan cache logging

        planner_lm = _get_lm(self.planner)
        planner_hist_start = len(planner_lm.history) if planner_lm else 0
        gen_timer = Timer()
        _prev_cum_in, _prev_cum_out = 0, 0

        result = None
        verifier_msg = ''
        failure_cases = defaultdict(int)
        verification_err = None
        prev_error_sig: str | None = None  # Track error signature for loop detection
        consecutive_same_error = 0
        _first_compiled = False
        _first_verified = False
        for attempt in range(num_retries):
            result = self.planner(verifier_msg)
            self._planner_attempts = attempt + 1
            self._last_plan_result = result

            # Record per-attempt token usage (delta from previous cumulative).
            _cum_in, _cum_out = _sum_usage(planner_lm, planner_hist_start)
            _attempt_metrics = PlannerAttemptMetrics(
                attempt=attempt + 1,
                input_tokens=_cum_in - _prev_cum_in,
                output_tokens=_cum_out - _prev_cum_out,
            )
            _prev_cum_in, _prev_cum_out = _cum_in, _cum_out

            # Plan generation failed (JSON/schema/build error) — feed error back and retry.
            if not result.ok:
                logger.warning(f"Plan generation failed (attempt {attempt + 1}): {result.error}")

                # Detect retry loops: extract a stable error signature and track repeats.
                # Prefix with "gen:" to avoid false matches against verification errors.
                error_sig = "gen:" + _error_signature(result.error)
                if error_sig == prev_error_sig:
                    consecutive_same_error += 1
                else:
                    consecutive_same_error = 1
                    prev_error_sig = error_sig

                escalation = ""
                if consecutive_same_error >= 2:
                    logger.warning(
                        f"[Retry loop] Same error repeated {consecutive_same_error}x: {error_sig}"
                    )
                    escalation = _escalation_guidance(result.error, consecutive_same_error)

                # Include the previous plan (if available) so the LLM can make
                # surgical fixes rather than regenerating from scratch.
                plan_context = ""
                if result.plan_str:
                    plan_context = (
                        f"\n\n## Your previous plan (fix this)\n"
                        f"```\n{result.plan_str}\n```"
                    )

                verifier_msg = (
                    f"\n\nGeneration failed on attempt {attempt + 1}."
                    f"\n\n{result.error}"
                    f"{plan_context}"
                    f"{escalation}"
                    f"\n\n## Instructions"
                    f"\n- Read the error message and the indicated location carefully."
                    f"\n- Fix the specific issue in your plan rather than rewriting from scratch."
                    f"\n- Do NOT repeat the same mistake — if a variable or type name was wrong, use the correct one from the available list."
                    f"\n- Rewrite from scratch ONLY if the plan structure is fundamentally broken."
                )
                _attempt_metrics.error_category = "gen:" + _error_signature(result.error)[:60]
                self._telemetry.plan_milestones.per_attempt.append(_attempt_metrics)
                continue

            self._last_compiled_plan = result.plan
            self._last_plan_result = result

            if not _first_compiled:
                _first_compiled = True
                _ms = self._telemetry.plan_milestones
                _ms.time_to_first_compiled_s = gen_timer.elapsed
                _ms.first_compiled_attempt = attempt + 1
                _ci, _co = _sum_usage(planner_lm, planner_hist_start)
                _ms.first_compiled_input_tokens = _ci
                _ms.first_compiled_output_tokens = _co

            if check_main and not "main" in result.plan:
                found_plans = list(result.plan.keys())
                logger.warning(f"Plan generation failed (attempt {attempt + 1}): 'main' label not found in plan.")

                # Track MissingMain in loop detection
                error_sig = "gen:MissingMain"
                if error_sig == prev_error_sig:
                    consecutive_same_error += 1
                else:
                    consecutive_same_error = 1
                    prev_error_sig = error_sig

                verifier_msg = (
                    f"\n\nGeneration failed on attempt {attempt + 1}."
                    f"\n\n## What went wrong\n"
                    f"No plan named 'main' found. Your plan defines: {found_plans}.\n"
                    f"\n## How to fix\n"
                    f"You must include a plan named 'main' as the entry point: `plan main {{ ... }}`.\n"
                    f"Rename your primary plan to 'main', or add a 'main' plan that is the entry point."
                )
                failure_cases["MissingMain"] += 1
                self._save_plan_json(planning_task, result, verifier_msg=verifier_msg, kind="MissingMain", attempt=attempt)
                _attempt_metrics.compiled = True
                _attempt_metrics.error_category = "MissingMain"
                self._telemetry.plan_milestones.per_attempt.append(_attempt_metrics)
                continue

            # Reject plans with cycles — the PVSG executor requires
            # acyclic plans.  Prompt the LLM to use for_each instead.
            main_plan_for_cycle = result.plan.get("main") or next(iter(result.plan.values()))
            from soteria.verify.dafny.emitter import _has_back_edges
            if _has_back_edges(main_plan_for_cycle):
                logger.warning(f"Plan rejected (attempt {attempt + 1}): contains cycles")

                error_sig = "gen:CyclicPlan"
                if error_sig == prev_error_sig:
                    consecutive_same_error += 1
                else:
                    consecutive_same_error = 1
                    prev_error_sig = error_sig

                verifier_msg = (
                    f"\n\nGeneration failed on attempt {attempt + 1}."
                    f"\n\n## What went wrong\n"
                    f"The plan contains cycles (goto loops back to an earlier state). "
                    f"Cyclic plans are not supported.\n"
                    f"\n## How to fix\n"
                    f"Do NOT use loops (a state that goes back to a previous state via goto). "
                    f"Instead, use `for_each(elem, list, do=tool(args))` to process "
                    f"multiple items in a single batch step. For example:\n"
                    f"  results = for_each(item, items, do=process_item(item))\n"
                )
                failure_cases["CyclicPlan"] += 1
                self._save_plan_json(planning_task, result, verifier_msg=verifier_msg, kind="CyclicPlan", attempt=attempt)
                _attempt_metrics.compiled = True
                _attempt_metrics.error_category = "CyclicPlan"
                self._telemetry.plan_milestones.per_attempt.append(_attempt_metrics)
                continue

            # Skip verification entirely when disabled.
            if not self.verify:
                _attempt_metrics.compiled = True
                self._telemetry.plan_milestones.per_attempt.append(_attempt_metrics)
                self._finalize_planner_telemetry(gen_timer, planner_lm, planner_hist_start)
                return result.plan

            # Single verification pass via verify_plan_partial: runs
            # well-formedness + Dafny/Z3 once, producing both the PVSG
            # fallback score and per-spec pass/fail for retry feedback.
            try:
                from soteria.verify.verifier import verify_plan_partial
                v_timer = Timer()

                # TimeTravel Tier 2: structural compatibility check
                main_plan = result.plan.get("main") or next(iter(result.plan.values()))
                if self._tt_reference_plan is not None and self._tt_initial_snapshot is not None:
                    self._check_tt_structural_compat(main_plan)

                partial = verify_plan_partial(
                    main_plan, self.specs,
                    backend=self.verification_backend,
                    tool_registry=self.tool_registry,
                )
                v_timer.stop()
                self._telemetry.plan_verification_time_s += v_timer.elapsed

                # Record per-call verification detail
                self._telemetry.verification.calls.append(VerificationDetail(
                    duration_s=v_timer.elapsed,
                    passed=not partial.unverified_specs,
                    num_errors=len(partial.unverified_specs),
                    backend=self.verification_backend or "dafny",
                    num_states=len(main_plan.states),
                    num_transitions=len(main_plan.transitions),
                ))
                self._telemetry.verification.total_time_s += v_timer.elapsed

                from soteria.utils.compile import reset_solver
                reset_solver()

                # Update PVSG fallback best-plan tracking
                score = len(partial.verified_specs)
                if score > self._best_plan_score:
                    self._best_plan_score = score
                    self._best_compiled_plan = result.plan
                    self._best_partial_result = partial
                    logger.debug(
                        f"[Planner] New best plan: {score}/{len(self.specs)} specs verified"
                    )

                if not partial.unverified_specs:
                    if not _first_verified:
                        _first_verified = True
                        _ms = self._telemetry.plan_milestones
                        _ms.time_to_first_verified_s = gen_timer.elapsed
                        _ms.first_verified_attempt = attempt + 1
                        _vi, _vo = _sum_usage(planner_lm, planner_hist_start)
                        _ms.first_verified_input_tokens = _vi
                        _ms.first_verified_output_tokens = _vo
                    logger.info(
                        f"Plan verification succeeded ({self.verification_backend} backend)."
                    )
                    self._save_plan_json(planning_task, result, None, attempt=attempt)
                    _attempt_metrics.compiled = True
                    _attempt_metrics.verified = True
                    self._telemetry.plan_milestones.per_attempt.append(_attempt_metrics)
                    self._finalize_planner_telemetry(gen_timer, planner_lm, planner_hist_start)
                    return result.plan

                # Build a VerificationError from unverified_reasons for
                # the retry loop feedback.
                msgs = []
                fixes = []
                first_spec_label = "Safety"
                for spec_obj, msg, fix in partial.unverified_reasons:
                    msgs.append(msg)
                    if fix:
                        fixes.append(fix)
                    # Extract real spec label from "FAIL [unattributed Dafny error, spec=X]"
                    # or fall back to the spec class name if message has no annotation.
                    if first_spec_label == "Safety":
                        import re as _re
                        _m = _re.search(r"spec=([A-Za-z][A-Za-z0-9_]*)", msg)
                        if _m:
                            first_spec_label = _m.group(1)
                exc = VerificationError(
                    "\n".join(msgs),
                    spec=first_spec_label,
                    fix="\n".join(fixes) if fixes else None,
                )
                raise exc

            except VerificationError as exc:
                logger.warning(f"Plan verification failed (attempt {attempt + 1}): {exc}")

                # Detect verification error loops.
                # Prefix with "verify:" to avoid false matches against gen errors.
                error_sig = "verify:" + _error_signature(exc.message)
                if error_sig == prev_error_sig:
                    consecutive_same_error += 1
                else:
                    consecutive_same_error = 1
                    prev_error_sig = error_sig

                escalation = ""
                if consecutive_same_error >= 2:
                    logger.warning(
                        f"[Retry loop] Same verification error repeated {consecutive_same_error}x"
                    )
                    escalation = _escalation_guidance(exc.message, consecutive_same_error)

                # Use structured error feedback with category-specific guidance.
                # Only include the full plan text on the first retry — on subsequent
                # retries it's already in history and resending it wastes ~2K tokens.
                verifier_msg = format_error_feedback(
                    spec=exc.spec,
                    message=exc.message,
                    fix=exc.fix,
                    plan_str=result.plan_str if (result and attempt == 0) else None,
                    attempt=attempt + 1,
                )
                if escalation:
                    verifier_msg += f"\n\n{escalation}"
                # For policy/invoke errors, remind the planner of available sub-plans.
                if exc.spec in ("Safety", "InvokeOutcome", "Adversarial") and self.planner is not None:
                    _catalog = self.planner.get_subplan_catalog()
                    if _catalog:
                        verifier_msg += (
                            "\n\n**Available Sub-plans (invoke these instead of re-implementing):**\n"
                            + _catalog
                        )
                verification_err = exc
                failure_cases[exc.spec] += 1
                self._save_plan_json(planning_task, result, verifier_msg=verifier_msg, kind=exc.spec, attempt=attempt)
                _attempt_metrics.compiled = True
                _attempt_metrics.error_category = exc.spec
                self._telemetry.plan_milestones.per_attempt.append(_attempt_metrics)
                if exc.spec == "Adversarial" and consecutive_same_error >= 2:
                    logger.error("Plan has no success path after repeated retries.")
                    break
                if consecutive_same_error >= 3:
                    logger.warning(
                        f"[Retry loop] Aborting — same {exc.spec} error repeated "
                        f"{consecutive_same_error}x with no progress."
                    )
                    break
            except UnrecoverableError as exc:
                logger.error(f"Unrecoverable error during plan verification: {exc}")
                self._save_plan_json(planning_task, result, verifier_msg=verifier_msg, kind=f"Bug: {exc}", attempt=attempt)
                _attempt_metrics.compiled = True
                _attempt_metrics.error_category = "UnrecoverableError"
                self._telemetry.plan_milestones.per_attempt.append(_attempt_metrics)
                raise
            except Exception as exc:
                traceback.print_exc()
                logger.error(f"Unexpected error during plan verification: {exc}")
                self._save_plan_json(planning_task, result, verifier_msg=verifier_msg, kind=f"Bug: {exc}", attempt=attempt)
                _attempt_metrics.compiled = True
                _attempt_metrics.error_category = f"Bug: {type(exc).__name__}"
                self._telemetry.plan_milestones.per_attempt.append(_attempt_metrics)
                raise VerificationError(
                    f"Unexpected error during plan verification: {exc}",
                    spec="Verification",
                )

        self._finalize_planner_telemetry(gen_timer, planner_lm, planner_hist_start)
        if verification_err is not None:
            last_error = (
                f"[{verification_err.spec}] {verification_err.message}"
            )
            if verification_err.fix:
                last_error += f"\nFix: {verification_err.fix}"
        elif result and not result.ok:
            last_error = result.error
        else:
            last_error = "plan generation produced no valid plan"
        if failure_cases:
            last_error += f"\nFailure breakdown: {dict(failure_cases)}"
        raise VerificationError(
            f"Failed to generate a valid plan after {num_retries} attempts. "
            f"Last error: {last_error}", spec="Verification" if verification_err is not None else "Generation"
        )

    def _finalize_planner_telemetry(
        self, gen_timer: Timer, planner_lm: dspy.LM | None, hist_start: int
    ) -> None:
        """Record planner generation time and token usage into ``_telemetry``."""
        total = gen_timer.elapsed
        self._telemetry.plan_generation_time_s = total - self._telemetry.plan_verification_time_s
        self._telemetry.plan_milestones.total_generation_time_s = total
        inp, out = _sum_usage(planner_lm, hist_start)
        self._telemetry.planner_input_tokens = inp
        self._telemetry.planner_output_tokens = out
        self._telemetry.planner_attempts = self._planner_attempts

    def _check_tt_structural_compat(self, plan: Plan) -> None:
        """TimeTravel Tier 2: verify structural compatibility with snapshot."""
        if self._tt_reference_plan is None or self._tt_initial_snapshot is None:
            return
        prefix = f"{plan.name} failed verification"
        snapshot = self._tt_initial_snapshot
        issues = []
        if snapshot.label not in plan.states:
            issues.append(
                f"Snapshot state '{snapshot.label}' not found in "
                f"the fixed plan. Available: {sorted(plan.states.keys())}."
            )
        else:
            fixed_typing = plan.typing_ctx.get(snapshot.label, {})
            for var_name in snapshot.context:
                if var_name.startswith("$"):
                    continue
                if var_name not in fixed_typing:
                    issues.append(
                        f"Variable '{var_name}' is missing at state "
                        f"'{snapshot.label}'. Declare it in the "
                        f"plan's inputs block."
                    )
        ref = self._tt_reference_plan
        if ref.input_names and plan.input_names:
            missing = set(ref.input_names) - set(plan.input_names)
            if missing:
                issues.append(
                    f"Missing input variables from the original "
                    f"plan: {sorted(missing)}."
                )
        if issues:
            raise VerificationError(
                f"{prefix}: fixed plan is incompatible "
                f"with the execution snapshot.\n"
                + "\n".join(f"- {i}" for i in issues),
                spec="StructuralCompatibility",
                fix="The fixed plan must preserve the original "
                    "state names and input variables. Do not "
                    "rename or remove states or inputs — only "
                    "modify guards, ensures clauses, or add new "
                    "states.\n" + "\n".join(f"- {i}" for i in issues),
            )
