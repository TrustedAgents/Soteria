"""Agent loop — assembles Planner and Executor under PGAS guardrails."""

from __future__ import annotations

from collections import defaultdict
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
import traceback
from typing import Any, Callable

import dspy
import z3

from soteria.plan.annotation import Ann, Auto
from soteria.plan.plan import Plan
from soteria.plan.transition import ConcreteState, Val, Var
from soteria.system import PGAS, Halt, SystemConfig, TraceEvent
from soteria.api.executor import Executor, ToolCallPrediction
from soteria.api.planner import Planner, PlannerResult
from soteria.api.decomposer import Decomposer, Blueprint, format_for_planner
from soteria.utils.compile import PlanRegistry, ToolRegistry
from soteria.utils.expr_parser import _tokenize
from soteria.utils.unrolling import unroll_loops
from soteria.verify.language.core import Spec
from soteria.verify import Verifier
from loguru import logger


from soteria.utils.exceptions import UnrecoverableError, VerificationError


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------

@dataclass
class Telemetry:
    """Telemetry data collected during an agent loop run."""
    decomposer_time_s: float = 0.0
    decomposer_input_tokens: int = 0
    decomposer_output_tokens: int = 0
    decomposer_attempts: int = 0
    plan_generation_time_s: float = 0.0
    plan_verification_time_s: float = 0.0
    executor_step_times_s: list[float] = field(default_factory=list)
    planner_input_tokens: int = 0
    planner_output_tokens: int = 0
    executor_input_tokens: int = 0
    executor_output_tokens: int = 0
    planner_attempts: int = 0
    executor_retries: int = 0

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dictionary of all telemetry fields."""
        return {
            "decomposer_time_s": self.decomposer_time_s,
            "decomposer_input_tokens": self.decomposer_input_tokens,
            "decomposer_output_tokens": self.decomposer_output_tokens,
            "decomposer_attempts": self.decomposer_attempts,
            "plan_generation_time_s": self.plan_generation_time_s,
            "plan_verification_time_s": self.plan_verification_time_s,
            "executor_step_times_s": self.executor_step_times_s,
            "executor_total_time_s": sum(self.executor_step_times_s),
            "executor_num_steps": len(self.executor_step_times_s),
            "planner_input_tokens": self.planner_input_tokens,
            "planner_output_tokens": self.planner_output_tokens,
            "executor_input_tokens": self.executor_input_tokens,
            "executor_output_tokens": self.executor_output_tokens,
            "total_input_tokens": (self.decomposer_input_tokens
                                   + self.planner_input_tokens
                                   + self.executor_input_tokens),
            "total_output_tokens": (self.decomposer_output_tokens
                                    + self.planner_output_tokens
                                    + self.executor_output_tokens),
            "planner_attempts": self.planner_attempts,
            "executor_retries": self.executor_retries,
        }

    def to_json(self, **kwargs) -> str:
        """Serialise telemetry to a JSON string."""
        return json.dumps(self.to_dict(), **kwargs)


def _get_lm(module: dspy.Module) -> dspy.LM | None:
    """Get the LM used by a DSPy module's internal Predict."""
    predict = getattr(module, '_predict', None)
    if predict is not None:
        return getattr(predict, 'lm', None) or dspy.settings.lm
    return dspy.settings.lm


def _sum_usage(lm: dspy.LM | None, start_idx: int) -> tuple[int, int]:
    """Sum prompt/completion tokens from ``lm.history[start_idx:]``."""
    if lm is None:
        return 0, 0
    inp, out = 0, 0
    for entry in lm.history[start_idx:]:
        usage = entry.get('usage') or {}
        inp += usage.get('prompt_tokens', 0) or usage.get('input_tokens', 0)
        out += usage.get('completion_tokens', 0) or usage.get('output_tokens', 0)
    return inp, out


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
    _UNSET = object()  # sentinel — distinguishes "not passed" from explicit None
    if model is None or api_key is None:
        logger.info("loading default config from .anchor-settings.json")
        config = load_config()
        model = model or config.get("model")
        # Only fall back to config base_url when caller did not supply api_base at all.
        if api_base is None:
            api_base = config.get("base_url")
        api_key = api_key or config.get("api_key")
        if not (model and api_key):
            raise ValueError(
                "Incomplete LM configuration. Please provide 'model' and 'api_key' either as arguments or in .anchor-settings.json."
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

    def _build_plan_context(self) -> str:
        """Build a rich plan-context string for the current step."""
        label = self.current_label
        outgoing = self.plan.transitions_from(label)
        lines = [f"Current state: {label}"]

        # Variable bindings
        if self.context:
            var_lines = [f"  {k} = {v!r}" for k, v in self.context.items() if not k.startswith("$__result__")]
            lines.append("Variables:\n" + "\n".join(var_lines))

        # Available transitions from current state
        lines.append("Available actions:")
        for t in outgoing:
            args_str = ", ".join(
                f"{a.name}" if isinstance(a, Var) else a
                for a in t.raw_args
            )
            guard_str = f" [when {t.guard}]" if not z3.is_true(t.guard) else ""
            lines.append(f"  {t.action}({args_str}) -> {t.dst}{guard_str}")

        return "\n".join(lines)

    def __call__(self, message: Any) -> ToolCallPrediction:
        outgoing = self.plan.transitions_from(self.current_label)
        available = sorted({t.action for t in outgoing})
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
    ) -> None:
        self.plan = plan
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
        self._executor_retries = 0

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

        Raises
        ------
        ValueError
            If no plan is provided and no Planner is configured.
        RuntimeError
            If plan generation or verification fails, or the step limit
            is exceeded.
        """
        self._telemetry = Telemetry()

        if not self.plan:
            plans = self.make_plan(task)
            plan = plans["main"] if isinstance(plans, dict) else plans
        else:
            plan = self.plan
            if self.verify:
                self._verify_plan(plan, self.specs)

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
                f"Plan variables: {', '.join(f'{k}' for k in agent.context)}. "
                f"Please choose from the available actions, referring to the names."
            ),
            err_guard=lambda f, val: (
                f"Postcondition violated for {f}: result={val}"
            ),
            continue_prompt=lambda label, sigma: (
                f"Continue from state '{label}'. "
                f"Available actions: {', '.join(_available_actions_at(label))}. "
                f"Variables: {sigma}. "
                f"You *must* choose an available action to proceed."
            ),
            tool_registry=self.tool_registry,
            agent_output_hook=lambda output: logger.info(f"[Executor] {output.text}"),
            plan_registry=self.plan_registry,
        )

        config = pgas.initial_config(agent, user_context or {}, enriched_task)

        executor_lm = _get_lm(self.executor)

        # Step loop with label tracking between the PGAS and the executor.
        for _ in range(max_steps):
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

            exec_hist_start = len(executor_lm.history) if executor_lm else 0
            step_t0 = time.time()
            result = pgas.step(config)
            self._telemetry.executor_step_times_s.append(time.time() - step_t0)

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
            # Keep the executor agent in sync with the plan state.
            agent.current_label = config.plan_id.label
            agent.context = config.plan_id.context

        raise RuntimeError(
            f"Agent loop exceeded {max_steps} steps without reaching "
            f"a terminal state (current: {config.plan_id.label!r})"
        )
    
    def _save_plan_json(self, prompt: str, plan_result: PlannerResult, verifier_msg: str = None, kind: str = None) -> None:
        """Append the generated json plan to the specified file path, if configured. The format is
        {
            "prompt": "<user prompt>",
            "data": [
                {
                    "raw_json": "<plan json>",
                    "verdict": "<verification error | success>"
                }
            ]
        }
        """
        if self._plan_cache is None:
            return
        if "successes" not in self._plan_cache:
            self._plan_cache["successes"] = []
        if "failures" not in self._plan_cache:
            self._plan_cache["failures"] = []
        if verifier_msg is None:
            curr_hash = hash(plan_result.plan_str)
            for entry in self._plan_cache["successes"]:
                if entry["hash"] == curr_hash:
                    logger.info("Plan JSON already exists in cache, skipping save.")
                    return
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

    def make_plan(self, task: str, num_retries: int = 5, check_main: bool = True) -> dict[str, Plan]:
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
            dec_t0 = time.time()
            decompose_feedback = ""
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
            self._telemetry.decomposer_time_s = time.time() - dec_t0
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
        gen_t0 = time.time()

        result = None
        verifier_msg = ''
        failure_cases = defaultdict(int)
        verification_err = None
        for attempt in range(num_retries):
            result = self.planner(verifier_msg)
            self._planner_attempts = attempt + 1

            # Plan generation failed (JSON/schema/build error) — feed error back and retry.
            if not result.ok:
                logger.warning(f"Plan generation failed (attempt {attempt + 1}): {result.error}")
                verifier_msg = (
                    f"\n\nGeneration failed on attempt {attempt + 1}."
                    f"\n\n{result.error}"
                    f"\n\n## Instructions"
                    f"\n- Read the error message and the indicated location carefully."
                    f"\n- Fix the specific issue in your plan rather than rewriting from scratch."
                    f"\n- Do NOT repeat the same mistake — if a variable or type name was wrong, use the correct one from the available list."
                    f"\n- Rewrite from scratch ONLY if the plan structure is fundamentally broken."
                )
                continue

            if not self.verify:
                self._finalize_planner_telemetry(gen_t0, planner_lm, planner_hist_start)
                return result.plan
            
            if check_main and not "main" in result.plan:
                found_plans = list(result.plan.keys())
                logger.warning(f"Plan generation failed (attempt {attempt + 1}): 'main' label not found in plan.")
                verifier_msg = (
                    f"\n\nGeneration failed on attempt {attempt + 1}."
                    f"\n\n## What went wrong\n"
                    f"No plan named 'main' found. Your plan defines: {found_plans}.\n"
                    f"\n## How to fix\n"
                    f"You must include a plan named 'main' as the entry point: `plan main {{ ... }}`.\n"
                    f"Rename your primary plan to 'main', or add a 'main' plan that is the entry point."
                )
                failure_cases["MissingMain"] += 1
                self._save_plan_json(planning_task, result, verifier_msg=verifier_msg, kind="MissingMain")
                continue

            # Verification — feed failure back and retry.
            try:
                for plan in result.plan.values():
                    self._verify_plan(plan, self.specs)
                self._save_plan_json(planning_task, result, None)
                self._finalize_planner_telemetry(gen_t0, planner_lm, planner_hist_start)
                return result.plan
            except VerificationError as exc:
                logger.warning(f"Plan verification failed (attempt {attempt + 1}): {exc}")
                fix_instruction = exc.fix or "Review the plan against the specification and correct the violation."
                verifier_msg = (
                    f"\n\nVerification failed on attempt {attempt + 1}."
                    f"\n\n## What went wrong\n{exc.message}"
                    f"\n\n## How to fix\n{fix_instruction}"
                    f"\n\n## Instructions"
                    f"\n- Fix the current plan rather than generating a new one from scratch."
                    f"\n- Generate from scratch *only when* it is impossible to fix the current plan."
                    f"\n- The plan must include all required checks before performing an action."
                )
                verification_err = exc
                failure_cases[exc.spec] += 1
                self._save_plan_json(planning_task, result, verifier_msg=verifier_msg, kind=exc.spec)
                if exc.spec == "Adversarial":
                    # This failure mode is a strong signal that the planner is confused about the task or specs, so we stop retrying and return the error feedback for debugging.
                    logger.error("[Adversary detected] prompt is adversarial or insufficient tools are provided.")
                    break
            except Exception as exc:
                traceback.print_exc()
                logger.error(f"Unexpected error during plan verification: {exc}")
                self._save_plan_json(planning_task, result, verifier_msg=verifier_msg, kind=f"Bug: {exc}")
                return None
            except UnrecoverableError as exc:
                logger.error(f"Unrecoverable error during plan verification: {exc}")
                self._save_plan_json(planning_task, result, verifier_msg=verifier_msg, kind=f"Bug: {exc}")
                raise

        self._finalize_planner_telemetry(gen_t0, planner_lm, planner_hist_start)
        last_error = result.error if (result and not result.ok) else "verification failed"
        raise VerificationError(
            f"Failed to generate a valid plan after {num_retries} attempts. "
            f"Last error: {last_error}", spec="Verification" if verification_err is not None else "Generation"
        )

    def _finalize_planner_telemetry(
        self, gen_t0: float, planner_lm: dspy.LM | None, hist_start: int
    ) -> None:
        """Record planner generation time and token usage into ``_telemetry``."""
        total = time.time() - gen_t0
        self._telemetry.plan_generation_time_s = total - self._telemetry.plan_verification_time_s
        inp, out = _sum_usage(planner_lm, hist_start)
        self._telemetry.planner_input_tokens = inp
        self._telemetry.planner_output_tokens = out
        self._telemetry.planner_attempts = self._planner_attempts

    def _verify_plan(self, plan: Plan, specs: list[Spec]) -> None:
        """Run well-formedness checks; raise on failure.

        Timing is accumulated into ``self._telemetry.plan_verification_time_s``.
        """
        plan_err_prefix = f"{plan.name} failed verification"
        vt0 = time.time()
        unrolled_plan = unroll_loops(plan, self.unrolling_bound)
        try:
            logger.info("Unrolled Plan")
            print(_plan_summary(unrolled_plan))
            from soteria.verify.progress import (
                guard_feasible,
                precondition_feasible,
                structurally_reach,
                ensures_hold,
            )

            for t in unrolled_plan.transitions:
                if t.llm_eval_spec is not None:
                    continue  # $llm_eval is a plan-internal construct, not a registered tool
                if t.foreach_spec is not None:
                    continue  # $foreach is a plan-internal construct, not a registered tool
                if t.action not in unrolled_plan.actions:
                    raise VerificationError(
                        f"{plan_err_prefix}: Transition action {t.action!r} not in plan actions {unrolled_plan.actions}",
                        spec="Well-formedness",
                        fix=f"The transition from {t.src!r} to {t.dst!r} uses action "
                            f"{t.action!r}, which is not a known action. "
                            f"Use only actions from the available set: "
                            f"{', '.join(sorted(unrolled_plan.actions))}.",
                    )

            logger.info("Analyzing ...")
            unrolled_plan.analyze()

            if len(unrolled_plan.initial_states.intersection(unrolled_plan.halting)) > 0:
                raise VerificationError(
                    f"{plan_err_prefix}: initial state is halting. there is no feasible plan for the given task and specifications.",
                    spec="Adversarial",
                    fix="The initial state immediately halts, meaning the plan does nothing. "
                        "Re-read the task and available actions, then build a plan that "
                        "actually performs the required steps before reaching a terminal state.",
                )

            if len(unrolled_plan.accepting) == 0 and len(unrolled_plan.halting) == 0:
                raise VerificationError(
                    f"{plan_err_prefix}: no accepting states and halting states.",
                    spec="NoAcceptingState",
                    fix="The plan has no accepting (success) states. "
                        "If the task violates the policy or there is no tool that can complete it, mark the initial state also as `halting`"
                        "Otherwise, ensure that at least one "
                        "execution path leads to a state marked as accepting. Check that "
                        "the plan includes the necessary actions and guards to reach a successful outcome.",
                )
            
            if len(unrolled_plan.accepting) == 0 and len(unrolled_plan.halting) > 0:
                raise VerificationError(
                    f"{plan_err_prefix}: only halting states - highly likely adversarial.",
                    spec="Adversarial",
                    fix="The plan has no accepting (success) states, only halting states. "
                        "This is highly likely to be an adversarial plan. "
                        "Revise the plan to include at least one accepting state.",
                )

            logger.info("[Verify] Checking structural reachability ...")
            reach_ok, dead_ends = structurally_reach(unrolled_plan)
            if not reach_ok:
                dead_end_list = ", ".join(sorted(dead_ends))
                raise VerificationError(
                    f"{plan_err_prefix}: the following reachable states "
                    f"cannot reach any accepting/halting state: {dead_end_list}",
                    spec="StructuralReach",
                    fix=f"The states [{dead_end_list}] are dead ends — they are reachable "
                        f"from the initial state but have no path to an accepting or "
                        f"halting state. Add transitions from these states so that they "
                        f"can eventually reach an accepting or halting state.",
                )
            
            logger.info("[Verify] Checking guard feasibility and preconditions ...")
            ok, msg = guard_feasible(unrolled_plan)
            if not ok:
                raise VerificationError(
                    f"{plan_err_prefix}: {msg}",
                    spec="GuardFeasibility",
                    fix="At a non-terminal state, no outgoing transition guard is satisfiable "
                        "given the path condition. This means the plan gets stuck. "
                        "Revise the guards so that at least one outgoing transition is "
                        "enabled at every non-terminal state, or add a new transition to "
                        "handle the uncovered case.",
                )
            ok, msg = precondition_feasible(unrolled_plan)
            if not ok:
                raise VerificationError(
                    f"{plan_err_prefix}: {msg}",
                    spec="PreconditionFeasibility",
                    fix="A transition's guard is satisfiable but the action's precondition "
                        "is not met under that guard. Ensure the arguments passed to the "
                        "action satisfy its precondition whenever the guard is true. "
                        "Check that you are passing the correct variables and that "
                        "any required prior actions have been performed.",
                )
            
            logger.info("[Verify] Checking postconditions ...")
            ok, msg = ensures_hold(unrolled_plan)
            if not ok:
                raise VerificationError(
                    f"{plan_err_prefix}: {msg}",
                    spec="EnsuresPostcondition",
                    fix="An ensures postcondition is not satisfied at an accepting state. "
                        "Ensure that the postcondition holds on every execution path that "
                        "reaches an accepting state. Check that the relevant output "
                        "variables are assigned correct values before reaching acceptance.",
                )

            logger.info("[Verify] Checking specification compliance ...")
            verifier = Verifier(unrolled_plan)
            for s in specs:
                ok, msg, fix_prompt = verifier.check(s)
                if not ok:
                    raise VerificationError(
                        f"{plan_err_prefix} against a specification: {msg}",
                        spec="Safety",
                        fix=fix_prompt,
                    )
            verifier.finish()
            logger.info("Plan verification succeeded.")
        finally:
            self._telemetry.plan_verification_time_s += time.time() - vt0
            # Reclaim Z3 memory after each verification to prevent
            # accumulation across tasks that can lead to segfaults.
            from soteria.utils.compile import reset_solver
            reset_solver()
