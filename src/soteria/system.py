"""
Agentic system guarded by a plan.

System = (M, G, ID, In, Out)     — Section 2 of the formalization.
Transition rules 1–5             — Section 3 of the formalization.

Rules:
  1   Step             — LLM generation, no tool call
  2   Invoke           — LLM requests a tool call, enabled transition found
  2a  Invoke-Guardrail — LLM requests a tool call, no enabled transition
  3   Call             — call approved, post-condition satisfied
  3a  Call-Rejected    — approval denied
  3b  Post-Fail        — post-condition violated → Halt⊥
  3c  Exec-Fail        — action execution error
  4   Drop             — tool call suppressed at accepting state
  5   Continue         — empty input queue, not accepting → continue prompt
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Callable

import z3

from .plan.annotation import Ann, ApprovalResult, Rejected, approve
from .plan.plan import Plan
from .plan.transition import ActionContract, ConcreteState, Transition, Val, Var, resolve_args
from loguru import logger


def _fmt(val: Any, max_len: int = 80) -> str:
    """Compact, truncated representation of a value for log messages."""
    s = repr(val) if not isinstance(val, str) else val
    return s if len(s) <= max_len else s[:max_len - 3] + "..."


def _fmt_args(args: tuple | None) -> str:
    if not args:
        return "()"
    return "(" + ", ".join(_fmt(a, 40) for a in args) + ")"


def _fmt_call(action: str, args: tuple | None) -> str:
    return f"{action}{_fmt_args(args)}"


# ---------------------------------------------------------------------------
# Pending action  δ = (τ, V̄)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Pending:
    """A matched transition with resolved argument values: δ = (τ, V̄)."""
    transition: Transition
    args: tuple[Val, ...]
    correction: str | None = None  # auto-correction note to prepend to tool result


# ---------------------------------------------------------------------------
# Plan ID  (q, δ)
# ---------------------------------------------------------------------------

@dataclass
class PlanID:
    """
    Instantaneous plan state:  ID = (q, δ)

      label   : identifies the current plan node (state label)
      context : σ — runtime variable-to-value mapping
      pending : δ ∈ (T × Val*) ∪ {ε}
    """
    label: str
    context: ConcreteState
    pending: Pending | None = None


# ---------------------------------------------------------------------------
# Trace logging
# ---------------------------------------------------------------------------

class Rule(enum.Enum):
    """Names of the transition rules from Section 3."""
    STEP              = "Step"               # 1
    INVOKE            = "Invoke"             # 2
    INVOKE_GUARDRAIL  = "Invoke-Guardrail"   # 2a
    CALL              = "Call"               # 3
    CALL_REJECTED     = "Call-Rejected"      # 3a
    POST_FAIL         = "Post-Fail"          # 3b
    EXEC_FAIL         = "Exec-Fail"          # 3c
    DROP              = "Drop"               # 4
    CONTINUE          = "Continue"           # 5
    LLM_EVAL          = "LLM-Eval"           # 6
    LLM_EVAL_FAIL     = "LLM-Eval-Fail"     # 6a
    REWIND            = "Rewind"             # 7  (TimeTravel)


@dataclass(frozen=True)
class TraceEvent:
    """One logged step: which rule fired and relevant runtime data.

    Provenance fields (populated for CALL / POST_FAIL rules):
      provenance  — maps each output variable to the set of input variable
                    names it depends on (use-define + update dependency flows).
      input_vars  — maps each parameter index to the set of variable names
                    used by that argument (for precise InputOf resolution).

    TimeTravel field:
      cached_from — for WRITE actions replayed from cache after a rewind,
                    points to the original TraceEvent from the first execution.
    """
    rule: Rule
    src_label: str
    dst_label: str | None = None
    action: str | None = None
    args: tuple[Val, ...] | None = None
    result: Val | None = None
    error: str | None = None
    provenance: dict[str, frozenset[str]] | None = None
    input_vars: tuple[frozenset[str], ...] | None = None
    cached_from: 'TraceEvent | None' = None
    # Transition update expressions (var_name → Z3 expr).  Recorded for
    # CALL and LLM_EVAL so the trajectory replay can reconstruct
    # variable assignments across subgoal boundaries.
    update: dict | None = None
    # Verified ensures clauses (list of Z3 BoolRef).  Recorded for
    # LLM_EVAL so the trajectory replay can assume them.
    ensures: list | None = None


# ---------------------------------------------------------------------------
# Snapshot (TimeTravel checkpoint)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Snapshot:
    """A saved SystemConfig checkpoint for TimeTravel rewind.

    Captures the plan state (label, context), queues, and trace/history
    lengths so they can be restored on rewind.
    """
    label: str
    context: ConcreteState
    input_queue: list[Any]
    output_history: list[Any]
    trace_len: int
    executor_history_len: int
    step_index: int


# ---------------------------------------------------------------------------
# Halt sentinel
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Halt:
    """Halt⊥ — specification violation (post-condition failure)."""
    action: str
    args: tuple[Val, ...]
    result: Val
    trace: list[TraceEvent]


def effective_trace(trace: list[TraceEvent]) -> list[TraceEvent]:
    """Build a clean trace as if no rewind happened.

    For cached WRITE events (``cached_from`` is set), substitutes the
    original event.  REWIND events are stripped entirely.  The result
    is a linear trace suitable for spec checking.
    """
    return [
        ev.cached_from if ev.cached_from is not None else ev
        for ev in trace
        if ev.rule != Rule.REWIND
    ]


# ---------------------------------------------------------------------------
# Configuration  C = (M, (q, δ), In, Out)
# ---------------------------------------------------------------------------

@dataclass
class SystemConfig:
    """
    C = (M, (q, δ), In, Out)

      agent          : M — LLM callable: history → output
      plan_id        : (label, σ, δ)
      input_queue    : In — list of messages, consumed head-first
      output_history : Out — list of agent outputs, most recent first
      trace          : ordered log of TraceEvents
    """
    agent: Callable[[Any], Any]
    plan_id: PlanID
    input_queue: list[Any]
    output_history: list[Any]
    trace: list[TraceEvent] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Plan-Guarded Agentic System
# ---------------------------------------------------------------------------

@dataclass
class PGAS:
    """
    System = (M, G, α, ParseCall, Eval, ErrToolCall, ErrGuard, continuePrompt)

    Bundles the plan G, intervention policy α, and all auxiliary
    functions so that step() / run() operate on a SystemConfig.
    """

    plan: Plan

    policy: Callable[[str, str, tuple[Val, ...]], Ann]
    """α : q × Actions × Val* → Ann"""

    parse_call: Callable[[Any], tuple[str, tuple[Var | Val, ...]] | None]
    """ParseCall : Str → (Actions × Lit*)? — extract action name and literal
    arguments from LLM output. Returns None if no tool call.
    Arguments are Lit = Var | Val: Var references are resolved against σ later."""

    eval_action: Callable[[str, tuple[Val, ...]], tuple[Val, None] | tuple[None, str]]
    """Eval : Actions × Val* → Val + Err — execute action; returns (result, None)
    on success or (None, error_str) on failure."""

    err_tool_call: Callable[[str, tuple[Val, ...], str], Any]
    """ErrToolCall : Actions × Val* × Str → Str — error feedback message."""

    err_guard: Callable[[str, Val], Any]
    """ErrGuard : Actions × Val → Str — feedback when a post-condition fails."""

    continue_prompt: Callable[[str, ConcreteState], Any]
    """continuePrompt : q → Str — synthesize a prompt for the agent to continue."""

    tool_registry: 'ToolRegistry'

    agent_output_hook: Callable[[Any], Any] = lambda x: None

    plan_registry: 'PlanRegistry | None' = None  # Optional PlanRegistry for hierarchical plans

    llm_eval_fn: Callable[[str, Any], str] | None = None
    """Optional raw-string LLM callable for llm_eval transitions.

    Signature: (prompt: str, spec: LLMEvalSpec) -> str

    When set, bypasses DSPy and uses this callable directly.
    The spec carries the optional ``model`` field so the implementer can
    dispatch to different models per-eval site."""

    llm_eval_tool_fn: Callable | None = None
    """Optional tool-calling LLM callable for llm_eval transitions.

    Signature::

        (spec: LLMEvalSpec, arg_values: dict[str, Any],
         last_error: str | None = None) -> dict[str, Any]

    When set, takes priority over both ``llm_eval_fn`` and DSPy.  Returns
    a parsed dict of output values directly (via LiteLLM tool calling),
    bypassing prompt construction and JSON parsing entirely.  On retries,
    ``last_error`` carries the ensures-check diagnostic from the previous
    attempt so the LLM can adjust its output."""

    llm_eval_lm: Any = None
    """Optional ``dspy.LM`` instance for llm_eval transitions.
    If None, uses ``dspy.settings.lm``."""

    task_context: str | None = None
    """Optional task context injected into every llm_eval prompt.

    When set (e.g. by the conversational agent), this string is prepended
    to the context section of llm_eval prompts so the LLM can see the
    user's task description and preferences when making decisions."""

    # ------------------------------------------------------------------
    # Initial configuration
    # ------------------------------------------------------------------

    def initial_config(
        self,
        agent: Callable[[Any], Any],
        user_context: ConcreteState,
        user_prompt: Any,
    ) -> SystemConfig:
        """C₀ = (M, (q₀ ∪ q_user, ε), [prompt_user], [])"""
        sigma = dict(self.plan.concrete_initial_ctx)
        sigma.update(user_context)
        return SystemConfig(
            agent=agent,
            plan_id=PlanID(
                label=self.plan.initial_label,
                context=sigma,
                pending=None,
            ),
            input_queue=[user_prompt],
            output_history=[],
        )

    # ------------------------------------------------------------------
    # Acceptance
    # ------------------------------------------------------------------

    def is_accepting(self, config: SystemConfig) -> bool:
        """q ∈ F  and  In = []  and  δ = ε"""
        return (
            config.plan_id.label in self.plan.accepting
            and not config.input_queue
            and config.plan_id.pending is None
        )

    def is_halting(self, config: SystemConfig) -> bool:
        """q ∈ H  and  In = []  and  δ = ε"""
        return (
            config.plan_id.label in self.plan.halting
            and not config.input_queue
            and config.plan_id.pending is None
        )

    # ------------------------------------------------------------------
    # enabled(q, f, v̄) → list[Transition]
    # ------------------------------------------------------------------

    def enabled(
        self,
        label: str,
        sigma: ConcreteState,
        f: str,
        v_bar: tuple[Var | Val, ...],
        *,
        strict_match: bool = True,
    ) -> list[tuple[Transition, tuple[Val, ...]]] | str:
        """
        Return transitions enabled at (q, f, v̄).

        A transition τ = (src, φ, dst, f', v̄', δ) is enabled iff:
          1. τ.src == label  and  τ.action == f
          2. τ.args == v̄  (pattern-level match, only when strict_match=True)
          3. V̄ = [q]v̄ resolves successfully
          4. Pre_f(V̄) = true
          5. φ(q) = true

        Parameters
        ----------
        strict_match : bool
            When True (default), condition 2 is enforced: the transition's
            declared arg pattern must equal v̄ (used for text-based agents
            where v̄ contains Var references).  When False, only arity is
            checked — suitable for tool-calling agents that pass concrete
            values directly.

        Returns list of (transition, V̄) pairs.
        """
        contract = self.plan.contracts.get(f)
        state = self.plan.states.get(label, {})
        result = []

        # Resolve V̄ = [q]v̄
        try:
            V_bar = resolve_args(v_bar, sigma, self.plan.typing_ctx[label], self.tool_registry.nominal_pyty_ctx, self.plan.sort_ctx)
        except Exception as exc:
            # Expression evaluation error (e.g., Z3 str() produces unparseable
            # output).  Return as a rejection so the executor can retry.
            logger.warning(f"[enabled] Argument resolution failed for {f}({v_bar}): {exc}")
            return f"Argument resolution error for {f!r}: {exc}"
        if V_bar is None:
            return f"{v_bar} is not defined in current context [{sigma.keys()}]"

        # Check precondition Pre_f(V̄)
        if contract is not None and not _check_pre(contract, V_bar):
            return f"Precondition for action {f!r} not satisfied by arguments {V_bar}"

        reasons = {}
        for t in self.plan.transitions_from(label):
            key = f"{t.src} → {t.dst} via {t.action}{t.raw_args}"
            if t.action != f:
                reasons[key] = f"action mismatch (expected {f!r})"
                continue
            if len(t.args) != len(v_bar):
                reasons[key] = f"arity mismatch (expected arguments {len(t.raw_args)}, got {len(v_bar)})"
                continue
            # Pattern-level match: τ.args == v̄  (skipped in arity-only mode)
            if strict_match and not all(x == y for x, y in zip(t.raw_args, v_bar)):
                reasons[key] = f"argument mismatch (expected {t.raw_args}, got {v_bar})"
                continue
            # Check guard φ(q)
            if not _eval_guard(t.guard, sigma, self.plan.typing_ctx[label]):
                reasons[key] = f"guard {t.guard} not satisfied"
                continue
            result.append((t, V_bar))

        if not result:
            return (
                f"No enabled transitions for action {f!r} with "
                f"{len(v_bar)} arg(s) at state {label!r}\n"
                f"Reasons:\n  " + "\n  ".join(f"{k}: {v}" for k, v in reasons.items())
            )

        return result

    def enabled_actions(self, label: str, sigma: ConcreteState) -> list[str]:
        """Return sorted list of action names with at least one guard-enabled
        transition at the given state."""
        typing_ctx = self.plan.typing_ctx.get(label, {})
        return sorted({
            t.action for t in self.plan.transitions_from(label)
            if _eval_guard(t.guard, sigma, typing_ctx)
        })

    # ------------------------------------------------------------------
    # Argument inference
    # ------------------------------------------------------------------

    def _infer_from_unique_action(
        self,
        label: str,
        sigma: ConcreteState,
        f: str,
    ) -> tuple[Transition, tuple[Val, ...]] | None:
        """If exactly one guard-enabled transition exists for action *f* at
        state *label*, resolve its declared arguments and return (τ, V̄).

        This is used when the executor picked the right action but supplied
        wrong arguments (due to syntax errors, typos, etc.).  If multiple
        transitions share the same action, inference is ambiguous and
        ``None`` is returned.
        """
        candidates: list[Transition] = []
        for t in self.plan.transitions_from(label):
            if t.action != f:
                continue
            if not _eval_guard(t.guard, sigma, self.plan.typing_ctx[label]):
                continue
            candidates.append(t)

        if len(candidates) != 1:
            return None  # ambiguous or no match

        t = candidates[0]
        # Check that all variable references are available in sigma
        # before attempting resolution.
        if any(isinstance(a, Var) and a.name not in sigma for a in t.raw_args):
            return None
        V_bar = resolve_args(
            t.raw_args, sigma,
            self.plan.typing_ctx[label],
            self.tool_registry.nominal_pyty_ctx,
            self.plan.sort_ctx,
        )
        if V_bar is None:
            return None

        contract = self.plan.contracts.get(f)
        if contract is not None and not _check_pre(contract, V_bar):
            return None

        return t, V_bar

    # ------------------------------------------------------------------
    # Single step  C → C' | Halt
    # ------------------------------------------------------------------

    def step(self, config: SystemConfig) -> SystemConfig | Halt:
        """
        Apply the first applicable transition rule and return the successor.

        Rules are checked in the order of the formalization.
        """
        pid = config.plan_id
        label, sigma, delta = pid.label, pid.context, pid.pending
        In = config.input_queue
        Out = config.output_history
        tr = config.trace

        _actions = ", ".join(sorted({t.action for t in self.plan.transitions_from(label)})) or "(none)"
        _ctx = ", ".join(f"{k}={v!r}" for k, v in sigma.items()) or "(empty)"
        _pending_str = _fmt_call(delta.transition.action, delta.args) if delta else "ε"
        _trace_str = " → ".join(e.rule.value for e in tr[-6:]) if tr else "(start)"
        logger.info(
            f"\n--- Step ---  state={label!r}  pending={_pending_str}  queue={len(In)}"
            f"\n  trace   : {_trace_str}"
            f"\n  actions : {_actions}"
        )

        def _next(
            event: TraceEvent,
            *,
            new_label: str | None = None,
            new_sigma: ConcreteState | None = None,
            new_pending: Pending | None = None,
            new_in: list[Any] | None = None,
            new_out: list[Any] | None = None,
        ) -> SystemConfig:
            # Append in-place instead of copying the full trace list on
            # every step.  The previous ``tr + [event]`` was O(n) per step,
            # leading to O(n²) total memory for an n-step execution.
            #
            # Shared-reference contract: the returned SystemConfig holds the
            # *same* list object as the caller's ``tr``.  Callers MUST NOT
            # mutate this list after handing off the config (e.g. via
            # list.clear()).  To discard the trace, reassign a new empty list
            # on the config instead (e.g. config._replace(trace=[])).
            tr.append(event)
            return SystemConfig(
                agent=config.agent,
                plan_id=PlanID(
                    label=new_label if new_label is not None else label,
                    context=new_sigma if new_sigma is not None else sigma,
                    pending=new_pending,
                ),
                input_queue=new_in if new_in is not None else In,
                output_history=new_out if new_out is not None else Out,
                trace=tr,
            )

        # ==============================================================
        # Phase 0: Auto-fire llm_eval and foreach transitions (Rule 6)
        # ==============================================================
        if delta is None:
            for t in self.plan.transitions_from(label):
                if t.llm_eval_spec is not None and _eval_guard(t.guard, sigma, self.plan.typing_ctx[label]):
                    result = self._execute_llm_eval(t, sigma, config)
                    if isinstance(result, Halt):
                        return result
                    return result
                if t.foreach_spec is not None and _eval_guard(t.guard, sigma, self.plan.typing_ctx[label]):
                    result = self._execute_foreach(t, sigma, config)
                    if isinstance(result, Halt):
                        return result
                    return result

            # Auto-fire noop-only states (routing transitions).
            # When all guard-enabled transitions at the current state are
            # noop, fire the first one without consulting the executor LLM.
            typing_ctx = self.plan.typing_ctx.get(label, {})
            guard_enabled = [
                t for t in self.plan.transitions_from(label)
                if _eval_guard(t.guard, sigma, typing_ctx)
            ]
            non_noop = [t for t in guard_enabled if t.action != "noop"]
            noop_enabled = [t for t in guard_enabled if t.action == "noop"]
            if not non_noop and noop_enabled:
                t = noop_enabled[0]
                new_sigma = _apply_update(
                    sigma, t.update, None, 0,
                    typing_ctx,
                    self.tool_registry.nominal_pyty_ctx,
                )
                prov, prov_input_vars = _transition_provenance(t, set(sigma.keys()))
                logger.info(
                    f"[Rule 6] Auto-fire noop  {label} -> {t.dst}"
                )
                return _next(
                    TraceEvent(
                        rule=Rule.CALL, src_label=label, action="noop",
                        args=(), result=0, dst_label=t.dst,
                        provenance=prov, input_vars=prov_input_vars,
                    ),
                    new_label=t.dst,
                    new_sigma=new_sigma,
                )

        # ==============================================================
        # Phase 1: pending action  δ = (τ, V̄)  → Rules 3, 3a, 3b, 3c
        # ==============================================================
        if delta is not None:
            tau, V_bar = delta.transition, delta.args
            f = tau.action

            # Approval
            ann = self.policy(label, f, V_bar)
            approval: ApprovalResult = approve(ann, f, V_bar)

            # Rule 3a: Call-Rejected
            if isinstance(approval, Rejected):
                logger.warning(f"[Rule 3a] Call-Rejected  {_fmt_call(f, V_bar)}  reason={approval.reason}")
                err_msg = self.err_tool_call(f, V_bar, approval.reason)
                if delta.correction is not None:
                    err_msg = f"{delta.correction} {err_msg}"
                return _next(
                    TraceEvent(
                        rule=Rule.CALL_REJECTED, src_label=label,
                        action=f, args=V_bar, error=approval.reason,
                    ),
                    new_pending=None,
                    new_in=[err_msg] + In,
                )

            # Approved — execute (sub-plan or regular tool)
            child_trace: list[TraceEvent] | None = None
            if tau.is_sub_plan and self.plan_registry is not None:
                result, error, child_trace = self._execute_sub_plan(tau, V_bar, config)
            else:
                result, error = self.eval_action(f, V_bar)

            # Compute provenance before error check so it's available
            # for both EXEC_FAIL and CALL trace events.
            contract = self.plan.contracts.get(f)
            prov, prov_input_vars = _transition_provenance(tau, set(sigma.keys()))

            # Rule 3c: Exec-Fail
            if error is not None:
                logger.warning(f"[Rule 3c] Exec-Fail  {_fmt_call(f, V_bar)}  error={_fmt(error)}")
                err_msg = self.err_tool_call(f, V_bar, error)
                if delta.correction is not None:
                    err_msg = f"{delta.correction} {err_msg}"
                result_cfg = _next(
                    TraceEvent(
                        rule=Rule.EXEC_FAIL, src_label=label,
                        action=f, args=V_bar, error=error,
                        provenance=prov, input_vars=prov_input_vars,
                    ),
                    new_pending=None,
                    new_in=[err_msg] + In,
                )
                # Append sub-plan inner trace so the replanner can see
                # what actually failed inside the sub-plan (e.g.
                # "Too many reservations"), not just the wrapper message.
                # tr is the same list referenced by result_cfg.trace.
                if child_trace:
                    tr.extend(child_trace)
                return result_cfg

            # Check postcondition
            if contract is not None and not _check_post(contract, V_bar, result):
                # Rule 3b: Post-Fail → Halt⊥
                logger.error(f"[Rule 3b] Post-Fail  {_fmt_call(f, V_bar)}  result={_fmt(result)} (post={contract.post.sexpr()})  -> HALT")
                tr.append(TraceEvent(
                    rule=Rule.POST_FAIL, src_label=label,
                    action=f, args=V_bar, result=result,
                    provenance=prov, input_vars=prov_input_vars,
                ))
                # Insert child trace after the POST_FAIL event
                if child_trace:
                    tr.extend(child_trace)
                return Halt(
                    action=f, args=V_bar, result=result,
                    trace=tr,
                )

            # Rule 3: Call — success
            new_sigma = _apply_update(
                sigma, tau.update, contract, result,
                self.plan.typing_ctx[label],
                self.tool_registry.nominal_pyty_ctx,
            )
            logger.info(
                f"[Rule 3] Call  {_fmt_call(f, V_bar)}  "
                f"-> result={_fmt(result)}  state={label!r} -> {tau.dst!r}"
            )
            exec_note = f"(Successfully executed! transition to {tau.dst})"
            if delta.correction is not None:
                exec_note = f"{delta.correction} {exec_note}"
            result_msg = f"{_tool_result(result)} {exec_note}"
            new_config = _next(
                TraceEvent(
                    rule=Rule.CALL, src_label=label, dst_label=tau.dst,
                    action=f, args=V_bar, result=result,
                    provenance=prov, input_vars=prov_input_vars,
                    update=tau.update if tau.update else None,
                ),
                new_label=tau.dst,
                new_sigma=new_sigma,
                new_pending=None,
                new_in=[result_msg] + In,
            )
            # Append child sub-plan trace AFTER the CALL event
            if child_trace:
                tr.extend(child_trace)
            return new_config

        # ==============================================================
        # Phase 2: no pending action  δ = ε
        # ==============================================================

        # --- Input available: Rules 1, 2, 2a, 4 ---
        if In:
            X, rest_In = In[0], In[1:]
            output = config.agent(X)
            self.agent_output_hook(output)

            # Parse the tool call; syntax errors are recoverable.
            parse_error: str | None = None
            try:
                parsed = self.parse_call(output)
            except Exception as exc:
                parse_error = str(exc)
                parsed = None

            # Rule 1: Step — no tool call
            if parsed is None and parse_error is None:
                logger.info(f"[Rule 1] Step  (no tool call)  output={_fmt(output)}")
                return _next(
                    TraceEvent(rule=Rule.STEP, src_label=label),
                    new_in=rest_In,
                    new_out=[output] + Out,
                )

            # If parse failed but we can extract the action name, try
            # argument inference.  Otherwise feed the error back.
            if parse_error is not None:
                # Attempt to extract the action name from the output even
                # though full parsing failed (the tool_name field is
                # typically set before argument parsing).
                f_guess = getattr(output, 'tool_name', None) if output is not None else None
                if f_guess is not None and label not in self.plan.accepting:
                    inferred = self._infer_from_unique_action(label, sigma, f_guess)
                    if inferred is not None:
                        tau, V_bar_resolved = inferred
                        correction = (
                            f"[Argument auto-corrected] Your call to {f_guess} had a syntax error "
                            f"({parse_error}), but the system inferred the correct arguments "
                            f"from the plan: {_fmt_args(V_bar_resolved)}."
                        )
                        logger.info(f"[Rule 2] Invoke (inferred after parse error)  {_fmt_call(f_guess, V_bar_resolved)}")
                        return _next(
                            TraceEvent(
                                rule=Rule.INVOKE, src_label=label,
                                action=f_guess, args=V_bar_resolved,
                            ),
                            new_pending=Pending(transition=tau, args=V_bar_resolved, correction=correction),
                            new_in=rest_In,
                            new_out=[output] + Out,
                        )
                # Cannot infer — feed error back for executor to retry
                logger.warning(f"[Parse error] {parse_error}")
                return _next(
                    TraceEvent(
                        rule=Rule.INVOKE_GUARDRAIL, src_label=label,
                        error=parse_error,
                    ),
                    new_in=[f"Syntax error in your tool call: {parse_error}. "
                            f"Please fix the arguments and try again."] + rest_In,
                    new_out=[output] + Out,
                )

            f, v_bar = parsed

            # Rule 4: Drop — at accepting state
            if label in self.plan.accepting:
                logger.info(f"[Rule 4] Drop  {_fmt_call(f, v_bar)}  (accepting state, suppressed)")
                return _next(
                    TraceEvent(rule=Rule.DROP, src_label=label, action=f, args=v_bar),
                    new_in=rest_In,
                )

            # Check enabled transitions
            enabled = self.enabled(label, sigma, f, v_bar)

            # Rule 2a: Invoke-Guardrail — no enabled transition
            if not isinstance(enabled, list):
                # Attempt argument inference: if only one transition is
                # enabled for this action (ignoring arg mismatch), use the
                # plan's declared arguments instead.
                inferred = self._infer_from_unique_action(label, sigma, f)
                if inferred is not None:
                    tau, V_bar_resolved = inferred
                    correction = (
                        f"[Argument auto-corrected] Your arguments for {f} did not "
                        f"match the plan. The system inferred the correct "
                        f"arguments: {_fmt_args(V_bar_resolved)}."
                    )
                    logger.info(f"[Rule 2] Invoke (inferred)  {_fmt_call(f, V_bar_resolved)}")
                    return _next(
                        TraceEvent(
                            rule=Rule.INVOKE, src_label=label,
                            action=f, args=V_bar_resolved,
                        ),
                        new_pending=Pending(transition=tau, args=V_bar_resolved, correction=correction),
                        new_in=rest_In,
                        new_out=[output] + Out,
                    )

                logger.warning(f"[Rule 2a] Invoke-Guardrail  {_fmt_call(f, v_bar)}  blocked={enabled}")
                return _next(
                    TraceEvent(
                        rule=Rule.INVOKE_GUARDRAIL, src_label=label,
                        action=f, args=v_bar, error=enabled,
                    ),
                    new_in=[self.err_tool_call(f, v_bar, enabled)] + rest_In,
                    new_out=[output] + Out,
                )

            # Rule 2: Invoke — pick the first enabled transition
            tau, V_bar_resolved = enabled[0]
            if len(enabled) > 1:
                names = [t.action for t, _ in enabled]
                logger.warning(
                    f"[Rule 2] Multiple enabled transitions for action {f!r}: "
                    f"{names}. Using first: {names[0]!r}."
                )
            logger.info(f"[Rule 2] Invoke  {_fmt_call(f, V_bar_resolved)}  -> δ pending")
            return _next(
                TraceEvent(
                    rule=Rule.INVOKE, src_label=label,
                    action=f, args=V_bar_resolved,
                ),
                new_pending=Pending(transition=tau, args=V_bar_resolved),
                new_in=rest_In,
                new_out=[output] + Out,
            )

        # --- No input: Rule 5 ---

        # Rule 5: Continue — not at accepting state, input queue empty
        if label not in self.plan.accepting:
            logger.warning(f"[Rule 5] Continue  state={label!r}  (queue empty, not accepting)")
            O = Out[0] if Out else None
            if O is None or self.parse_call(O) is None:
                return _next(
                    TraceEvent(rule=Rule.CONTINUE, src_label=label),
                    new_in=[self.continue_prompt(label, sigma)],
                )

        raise RuntimeError(
            f"No transition rule applicable: label={label!r}, "
            f"delta={delta!r}, |In|={len(In)}"
        )

    # ------------------------------------------------------------------
    # Run loop
    # ------------------------------------------------------------------

    def run(
        self,
        config: SystemConfig,
        max_steps: int = 1000,
        on_step: Callable[['SystemConfig'], None] | None = None,
        max_repeated_errors: int = 2,
    ) -> tuple[SystemConfig | Halt, list[TraceEvent]]:
        """
        Repeatedly apply step() until acceptance, halting, or Halt⊥,
        up to *max_steps*.

        Returns ``(config, trace)`` in all cases — never raises on
        step-limit or repeated-error exhaustion.

        Parameters
        ----------
        on_step : callable, optional
            Invoked with the new config after every successful step.
            Useful for synchronising external state (e.g. an agent's
            current-label tracker) during sub-plan execution.
        max_repeated_errors : int
            If any single error message is seen more than this many
            times, return the current config with its trace.
            Set to 0 to disable.
        """
        error_counts: dict[str, int] = {}
        exec_fail_counts: dict[tuple[str, str], int] = {}
        for _ in range(max_steps):
            if self.is_accepting(config) or self.is_halting(config):
                return config, config.trace
            result = self.step(config)
            if isinstance(result, Halt):
                return result, result.trace
            config = result
            if on_step is not None:
                on_step(config)
            if max_repeated_errors > 0 and config.trace:
                last = config.trace[-1]
                if last.error is not None:
                    error_counts[last.error] = error_counts.get(last.error, 0) + 1
                    if error_counts[last.error] > max_repeated_errors:
                        logger.error(
                            f"Repeated error ({error_counts[last.error]}x): {last.error}"
                        )
                        return config, config.trace
                if last.rule == Rule.EXEC_FAIL and last.action and last.src_label:
                    key = (last.src_label, last.action)
                    exec_fail_counts[key] = exec_fail_counts.get(key, 0) + 1
                    if exec_fail_counts[key] > max_repeated_errors:
                        logger.error(
                            f"Action {last.action!r} at state {last.src_label!r} "
                            f"failed {exec_fail_counts[key]}x — aborting"
                        )
                        return config, config.trace
        logger.error(f"Exceeded max_steps={max_steps} without termination")
        return config, config.trace

    # ------------------------------------------------------------------
    # Sub-plan execution
    # ------------------------------------------------------------------

    def _execute_sub_plan(
        self,
        tau: Transition,
        args: tuple[Val, ...],
        parent_config: 'SystemConfig',
    ) -> tuple[Val, None, list[TraceEvent]] | tuple[None, str, list[TraceEvent]]:
        """Execute a sub-plan by running a child PGAS to completion.

        The sub-plan inherits the parent's LLM agent, policy, and tool
        registry.  Returns a z3-compatible result value:

        * Plans **with** halting states produce a ``PResult`` datatype:
          ``accepted(out₁, …)`` or ``halted()``.
        * Plans **without** halting states produce the raw output value
          (single output) or a ``PResult`` tuple (multiple outputs).

        A postcondition violation inside the child (Halt⊥) is
        propagated as an execution error (Rule 3c in the parent).
        """
        from soteria.utils.compile import to_z3

        name = tau.sub_plan_name
        sub_plan = self.plan_registry.get_plan(name)
        result_sort = self.plan_registry.get_result_sort(name)
        has_halting = len(sub_plan.halting) > 0

        # --- map parent args → sub-plan input variables ----------------
        input_names = (
            sub_plan.input_names
            or list(sub_plan.concrete_initial_ctx.keys())
        )
        sub_inputs: ConcreteState = {
            input_names[i]: val
            for i, val in enumerate(args)
            if i < len(input_names)
        }

        # --- build child-specific callbacks ----------------------------
        def _child_actions_at(label: str) -> list[str]:
            return sorted({t.action for t in sub_plan.transitions_from(label)})

        def child_continue(label: str, sigma: ConcreteState) -> str:
            return (
                f"[Sub-plan '{name}'] Continue from state '{label}'. "
                f"Available actions: {', '.join(_child_actions_at(label))}. "
                f"Variables: {sigma}. "
                f"You *must* choose an available action to proceed."
            )

        def child_err_tool(f: str, v_bar: tuple[Val, ...], reason: str) -> str:
            return (
                f"[Sub-plan '{name}'] Error calling {f}({v_bar}): {reason}. "
                f"Please choose from the available actions."
            )

        # --- create child PGAS -----------------------------------------
        child = PGAS(
            plan=sub_plan,
            plan_registry=self.plan_registry,
            policy=self.policy,
            parse_call=self.parse_call,
            eval_action=self.eval_action,
            err_tool_call=child_err_tool,
            err_guard=self.err_guard,
            continue_prompt=child_continue,
            tool_registry=self.tool_registry,
            agent_output_hook=self.agent_output_hook,
            llm_eval_tool_fn=self.llm_eval_tool_fn,
            llm_eval_fn=self.llm_eval_fn,
            llm_eval_lm=self.llm_eval_lm,
            task_context=self.task_context,
        )

        child_config = child.initial_config(
            agent=parent_config.agent,
            user_context=sub_inputs,
            user_prompt=(
                f"Execute sub-plan '{name}' with inputs: "
                + ", ".join(f"{k}={_fmt(v)}" for k, v in sub_inputs.items())
            ),
        )

        # --- switch the shared agent to child plan context -------------
        agent = parent_config.agent
        saved_agent_state = None
        if hasattr(agent, 'plan') and hasattr(agent, 'current_label'):
            saved_pgas = getattr(agent, '_pgas', None)
            saved_agent_state = (agent.plan, agent.current_label, agent.context, saved_pgas)
            agent.plan = sub_plan
            agent.current_label = sub_plan.initial_label
            agent.context = dict(sub_inputs)
            if hasattr(agent, '_pgas'):
                agent._pgas = child

        def _sync_agent(cfg: 'SystemConfig') -> None:
            if hasattr(agent, 'current_label'):
                agent.current_label = cfg.plan_id.label
                agent.context = cfg.plan_id.context

        # --- run child PGAS --------------------------------------------
        logger.info(f"[Sub-plan] Entering '{name}'  inputs={sub_inputs}")
        try:
            result_config, child_trace = child.run(child_config, on_step=_sync_agent)
        finally:
            # Restore parent plan context regardless of outcome
            if saved_agent_state is not None:
                agent.plan, agent.current_label, agent.context, agent._pgas = saved_agent_state
        logger.info(
            f"[Sub-plan] Exiting '{name}'  "
            f"terminal={'Halt⊥' if isinstance(result_config, Halt) else result_config.plan_id.label}"
        )

        # --- Halt⊥ in child → treat as halted (go to halted branch) ----
        if isinstance(result_config, Halt):
            logger.warning(
                f"[Sub-plan] '{name}' halted (Halt⊥) on action "
                f"{result_config.action}"
            )
            if has_halting:
                return result_sort.constructor(1)(), None, child_trace
            return None, (
                f"Sub-plan '{name}' failed: postcondition violation "
                f"on {result_config.action}"
            ), child_trace

        # --- construct z3-compatible result ----------------------------
        ctx = result_config.plan_id.context
        output_names = list(sub_plan.output_vars.keys())
        output_sorts = list(sub_plan.output_vars.values())

        if child.is_accepting(result_config):
            output_z3 = [
                to_z3(ctx[v], s) for v, s in zip(output_names, output_sorts)
            ]
            if has_halting:
                # PResult.accepted(out₁, …)
                return result_sort.constructor(0)(*output_z3), None, child_trace
            if len(output_names) == 1:
                return ctx[output_names[0]], None, child_trace
            # Multiple outputs, no halting → PResult.result(out₁, …)
            return result_sort.constructor(0)(*output_z3), None, child_trace

        if child.is_halting(result_config):
            if has_halting:
                # PResult.halted()
                return result_sort.constructor(1)(), None, child_trace
            return None, f"Sub-plan '{name}' halted but has no declared halting states", child_trace

        inner_error = _last_child_error(child_trace)
        msg = f"Sub-plan '{name}' did not reach a terminal state"
        if inner_error:
            msg += f" (inner error: {inner_error})"
        return None, msg, child_trace

    # ------------------------------------------------------------------
    # Foreach execution
    # ------------------------------------------------------------------

    def _execute_foreach(
        self,
        transition: Transition,
        sigma: ConcreteState,
        config: SystemConfig,
    ):
        """Execute a foreach loop: call the tool for each list element.

        Emits one ``Rule.CALL`` TraceEvent per element with per-element
        provenance tracking (each element's result depends on the specific
        args used for that call).  The last event additionally defines
        ``result_var`` so downstream provenance queries resolve correctly.
        """
        from soteria.utils.compile import eval_z3, to_z3, from_z3
        from soteria.utils.z3_types import list_elem_sort
        from soteria.verify.language.pgraph import _free_vars

        fs = transition.foreach_spec
        label = transition.src
        tr = config.trace
        In = config.input_queue
        Out = config.output_history
        pyty_ctx = self.plan.tool_registry.nominal_pyty_ctx if self.plan.tool_registry else {}
        z3ty_ctx = self.plan.typing_ctx.get(label, {})

        # Evaluate list expression to get concrete list
        subs = []
        for v, val in sigma.items():
            if v in z3ty_ctx:
                subs.append((z3.Const(v, z3ty_ctx[v]), to_z3(val, z3ty_ctx[v])))
        list_z3 = z3.simplify(z3.substitute(fs.list_expr, *subs)) if subs else fs.list_expr
        concrete_list = eval_z3(list_z3, pyty_ctx)
        if not isinstance(concrete_list, list):
            concrete_list = [concrete_list]

        es = list_elem_sort(fs.list_expr.sort())
        list_var_names = frozenset(
            n for n in _free_vars(fs.list_expr) if n in sigma
        )

        # Evaluate elem guard and call tool for each element
        results = []
        elem_events: list[tuple[tuple, tuple[frozenset[str], ...], Any]] = []
        for elem in concrete_list:
            # Check elem guard if present
            if fs.elem_guard is not None:
                elem_z3 = to_z3(elem, es)
                guard_subs = subs + [(z3.Const(fs.elem_var, es), elem_z3)]
                guard_val = z3.simplify(z3.substitute(fs.elem_guard, *guard_subs))
                if not z3.is_true(guard_val):
                    guard_py = eval_z3(guard_val, pyty_ctx)
                    if guard_py is not True:
                        continue  # Skip this element

            # Resolve args and track per-arg variable dependencies
            elem_z3 = to_z3(elem, es)
            resolved_args = []
            per_arg_vars: list[frozenset[str]] = []
            for arg in fs.args_template:
                if isinstance(arg, Var):
                    if arg.name == fs.elem_var:
                        resolved_args.append(elem)
                        per_arg_vars.append(list_var_names)
                    elif arg.name in sigma:
                        resolved_args.append(sigma[arg.name])
                        per_arg_vars.append(frozenset({arg.name}))
                    else:
                        resolved_args.append(arg)
                        per_arg_vars.append(frozenset())
                elif isinstance(arg, z3.ExprRef):
                    arg_sub = z3.simplify(z3.substitute(arg, *subs, (z3.Const(fs.elem_var, es), elem_z3)))
                    resolved_args.append(eval_z3(arg_sub, pyty_ctx))
                    fv = _free_vars(arg)
                    names = {n for n in fv if n in sigma and n != fs.elem_var}
                    if fs.elem_var in fv:
                        names |= list_var_names
                    per_arg_vars.append(frozenset(names))
                else:
                    resolved_args.append(arg)
                    per_arg_vars.append(frozenset())

            # Call the tool
            tool_result, error = self.eval_action(fs.action, tuple(resolved_args))
            if error is not None:
                logger.warning(f"[Foreach] Error calling {fs.action} for element {elem}: {error}")
                tr.append(TraceEvent(
                    rule=Rule.EXEC_FAIL, src_label=label,
                    action=fs.action, args=tuple(resolved_args),
                    result=None, error=error,
                ))
                return Halt(
                    action=fs.action,
                    args=tuple(resolved_args),
                    result=None,
                    trace=tr,
                )

            # Check postcondition for each element (Rule 3b parity)
            contract = self.plan.contracts.get(fs.action)
            if contract is not None and not _check_post(contract, tuple(resolved_args), tool_result):
                logger.error(
                    f"[Foreach] Post-Fail for {fs.action} on element {elem} "
                    f"(post={contract.post.sexpr()}) -> HALT"
                )
                tr.append(TraceEvent(
                    rule=Rule.POST_FAIL, src_label=label,
                    action=fs.action, args=tuple(resolved_args),
                    result=tool_result,
                    provenance={}, input_vars=(),
                ))
                return Halt(
                    action=fs.action,
                    args=tuple(resolved_args),
                    result=tool_result,
                    trace=tr,
                )

            results.append(tool_result)
            elem_events.append((tuple(resolved_args), tuple(per_arg_vars), tool_result))

        # Emit per-element trace events with per-element provenance.
        # Each element's tool result depends on that element's specific args.
        # The last event also defines result_var for downstream provenance.
        for i, (args_i, input_vars_i, result_i) in enumerate(elem_events):
            all_arg_vars = frozenset().union(*input_vars_i) if input_vars_i else frozenset()
            prov: dict[str, frozenset[str]] = {
                f"$__result__{fs.action}_{i}": all_arg_vars,
            }
            is_last = (i == len(elem_events) - 1)
            if is_last:
                # result_var collects all element results
                prov[fs.result_var] = all_arg_vars | list_var_names
            tr.append(TraceEvent(
                rule=Rule.CALL, src_label=label,
                dst_label=transition.dst if is_last else None,
                action=fs.action, args=args_i, result=result_i,
                provenance=prov, input_vars=input_vars_i,
            ))

        # Empty list: emit a single event for the transition
        if not elem_events:
            tr.append(TraceEvent(
                rule=Rule.CALL, src_label=label, dst_label=transition.dst,
                action=fs.action, args=(), result=None,
                provenance={fs.result_var: list_var_names}, input_vars=(),
            ))

        # Apply update: result_var = results list
        new_sigma = dict(sigma)
        new_sigma[fs.result_var] = results

        # Apply any additional updates from the transition
        if transition.update:
            for var, expr in transition.update.items():
                if var == fs.result_var:
                    continue  # Already handled
                val_subs = [(z3.Const(v, z3ty_ctx[v]), to_z3(new_sigma[v], z3ty_ctx[v])) for v in new_sigma if v in z3ty_ctx]
                # Also substitute the $__foreach_results__ sentinel constant that compile.py
                # stores in the update expression for the result variable of foreach.
                if fs.result_var in z3ty_ctx:
                    val_subs.append((
                        z3.Const("$__foreach_results__", z3ty_ctx[fs.result_var]),
                        to_z3(results, z3ty_ctx[fs.result_var]),
                    ))
                evaluated = z3.simplify(z3.substitute(expr, *val_subs))
                new_sigma[var] = eval_z3(evaluated, pyty_ctx)

        logger.info(f"[Foreach] {fs.action} called {len(results)} times, results → {fs.result_var}")

        return SystemConfig(
            agent=config.agent,
            plan_id=PlanID(
                label=transition.dst,
                context=new_sigma,
                pending=None,
            ),
            input_queue=In,
            output_history=Out,
            trace=tr,
        )

    # ------------------------------------------------------------------
    # LLM-Eval execution
    # ------------------------------------------------------------------

    def _execute_llm_eval(
        self,
        tau: Transition,
        sigma: ConcreteState,
        config: SystemConfig,
    ) -> 'SystemConfig | Halt':
        """Execute an llm_eval transition by prompting the LLM and checking ensures.

        Auto-fires the transition: constructs a prompt from the spec, calls the
        LLM, parses the result, checks the postcondition (ensures), and applies
        the state update.  Retries up to ``spec.retries`` times on failure.

        Returns the successor SystemConfig on success, or Halt on
        postcondition violation after all retries are exhausted.
        """
        from soteria.utils.compile import to_z3, from_z3, check_tauto
        from soteria.plan.transition import LLMEvalSpec

        spec: LLMEvalSpec = tau.llm_eval_spec
        label = config.plan_id.label
        In = config.input_queue
        Out = config.output_history
        tr = config.trace

        # Resolve argument values from sigma.
        arg_values: dict[str, Val] = {}
        for aname in spec.arg_names:
            if aname in sigma:
                arg_values[aname] = sigma[aname]

        # Call the LLM and parse structured output.
        last_error: str | None = None
        eval_history = None  # dspy.History for retry context
        for attempt in range(spec.retries + 1):
            try:
                if self.llm_eval_tool_fn is not None:
                    # Tool-calling path: returns parsed dict directly.
                    parsed_values = self.llm_eval_tool_fn(spec, arg_values, last_error=last_error)
                elif self.llm_eval_fn is not None:
                    # Custom callable path (raw string).
                    prompt = _build_llm_eval_prompt(spec, arg_values,
                                                   task_context=self.task_context)
                    if last_error is not None:
                        prompt += f"\n\n[Previous attempt failed: {last_error}. Please try again.]"
                    raw_response = self.llm_eval_fn(prompt, spec)
                    parsed_values = _parse_llm_eval_response(
                        raw_response, spec,
                        self.tool_registry.nominal_pyty_ctx,
                        self.plan.sort_ctx,
                    )
                else:
                    # DSPy structured output path with history for retries.
                    parsed_values, eval_history = _dspy_llm_eval(
                        spec, arg_values,
                        self.tool_registry.nominal_pyty_ctx,
                        self.plan.sort_ctx,
                        lm=self.llm_eval_lm,
                        last_error=last_error,
                        history=eval_history,
                        task_context=self.task_context,
                    )
            except Exception as exc:
                last_error = f"Parse error: {exc}"
                logger.warning(f"[Rule 6a] LLM-Eval parse error (attempt {attempt+1}/{spec.retries+1}): {exc}")
                continue

            # Check ensures postcondition concretely.
            # Pass the full state sigma (not just llm_eval args) so that
            # ensures clauses referencing outer plan variables get substituted.
            ensures_ok, ensures_diag = _check_llm_eval_ensures(
                spec, parsed_values, arg_values, self.plan.sort_ctx,
                sigma=sigma, typing_ctx=self.plan.typing_ctx.get(label, {}),
            )
            if ensures_ok:
                # Success — apply update and transition.
                if len(spec.output_names) == 1:
                    result_val = parsed_values[spec.output_names[0]]
                    contract = tau.contract
                    new_sigma = _apply_update(
                        sigma, tau.update, contract, result_val,
                        self.plan.typing_ctx[label],
                        self.tool_registry.nominal_pyty_ctx,
                    )
                else:
                    # Multi-output: directly assign each output variable
                    # to sigma, bypassing the synthetic datatype round-trip.
                    new_sigma = dict(sigma)
                    for oname in spec.output_names:
                        new_sigma[oname] = parsed_values[oname]

                logger.info(
                    f"[Rule 6] LLM-Eval  outputs={parsed_values}  "
                    f"state={label!r} -> {tau.dst!r}"
                )
                prov, prov_input_vars = _transition_provenance(tau, set(sigma.keys()))
                tr.append(TraceEvent(
                    rule=Rule.LLM_EVAL, src_label=label, dst_label=tau.dst,
                    action=tau.action, args=tuple(arg_values.values()),
                    result=parsed_values,
                    provenance=prov, input_vars=prov_input_vars,
                    update=tau.update if tau.update else None,
                    ensures=[spec.ensures] if spec.ensures is not None else None,
                ))
                return SystemConfig(
                    agent=config.agent,
                    plan_id=PlanID(
                        label=tau.dst,
                        context=new_sigma,
                        pending=None,
                    ),
                    input_queue=In,
                    output_history=Out,
                    trace=tr,
                )
            else:
                last_error = ensures_diag
                logger.warning(
                    f"[Rule 6a] LLM-Eval ensures failed (attempt {attempt+1}/{spec.retries+1}): "
                    f"values={parsed_values}\n  {ensures_diag}"
                )

        # All retries exhausted — halt.
        logger.error(f"[Rule 6a] LLM-Eval failed after {spec.retries+1} attempts at state {label!r}")
        tr.append(TraceEvent(
            rule=Rule.LLM_EVAL_FAIL, src_label=label,
            action=tau.action, error=last_error,
        ))
        return Halt(
            action=tau.action,
            args=tuple(arg_values.values()),
            result=None,
            trace=tr,
        )


# ===========================================================================
# LLM-Eval: DSPy structured output
# ===========================================================================

import dspy as _dspy


def _serialize_val(v: Any) -> str:
    """Serialize a plan value to JSON for LLM prompts.

    Uses ``model_dump_json`` for Pydantic models, ``json.dumps`` for
    plain dicts/lists, and ``repr`` as a fallback.  Lists of models are
    serialized element-wise to avoid repr truncation.
    """
    import json as _json

    if hasattr(v, 'model_dump_json'):
        return v.model_dump_json()
    if isinstance(v, (list, tuple)):
        parts = [_serialize_val(item) for item in v]
        return "[" + ", ".join(parts) + "]"
    if isinstance(v, dict):
        entries = []
        for dk, dv in v.items():
            entries.append(f"{_json.dumps(dk)}: {_serialize_val(dv)}")
        return "{" + ", ".join(entries) + "}"
    if isinstance(v, (str, int, float, bool)) or v is None:
        return _json.dumps(v)
    return repr(v)


class _LLMEvalSignature(_dspy.Signature):
    """Compute values from context.  Return ONLY the JSON object as a string."""
    task: str = _dspy.InputField(desc="Instructions, output schema, and constraints.")
    context: str = _dspy.InputField(desc="Variable bindings available as context.")
    error_feedback: str = _dspy.InputField(desc="Error from the previous attempt, or empty if first try.")
    history: _dspy.History = _dspy.InputField()
    result_json: str = _dspy.OutputField(desc="A JSON object string matching the schema in task. Must include ALL requested fields. Output ONLY valid JSON, no markdown fences.")


def _dspy_llm_eval(
    spec: 'LLMEvalSpec',
    arg_values: dict[str, Val],
    pyty_ctx: dict[str, type],
    sort_ctx: dict[str, 'z3.SortRef'],
    lm: Any = None,
    last_error: str | None = None,
    history: '_dspy.History | None' = None,
    task_context: str | None = None,
) -> tuple[dict[str, Val], '_dspy.History']:
    """Execute an llm_eval via DSPy with a typed ``dict`` output field.

    Returns ``(parsed_values, updated_history)`` so the caller can feed
    history back on retry — matching the pattern in
    :class:`~soteria.api.planner.Planner`.
    """
    import json as _json
    from soteria.utils.compile import make_value_for

    if history is None:
        history = _dspy.History(messages=[])

    # Build a concrete task description with an example of the expected output.
    # Use actual empty/zero values (not angle-bracket placeholders) so the LLM
    # understands these are real JSON values it must fill in, not template markers.
    def _example_for(otype: str) -> Any:
        if otype in ("int",):
            return 0
        if otype in ("real", "float"):
            return 0.0
        if otype in ("bool",):
            return True
        if otype in ("str", "string"):
            return ""
        if otype.startswith("list[") and otype.endswith("]"):
            return [_example_for(otype[5:-1])]
        py_type = pyty_ctx.get(otype)
        if py_type is not None and hasattr(py_type, 'model_fields'):
            return {fn: _example_for(getattr(fi.annotation, '__name__', str(fi.annotation)).lower())
                    for fn, fi in py_type.model_fields.items()}
        return None

    example_obj = {}
    for oname, otype in zip(spec.output_names, spec.output_type_strs):
        example_obj[oname] = _example_for(otype)

    task_lines: list[str] = []
    if spec.hint:
        task_lines.append(f"Task: {spec.hint}")
    task_lines.append(f"Output schema (return ALL fields as a JSON object): {_json.dumps(example_obj)}")
    if spec.ensures_str and spec.ensures_str.strip().lower() not in ("true", ""):
        task_lines.append(f"Your output must satisfy this constraint: {spec.ensures_str}")

    # Build context string — use JSON serialization so the LLM sees
    # full structured data (Pydantic models, nested lists) without truncation.
    ctx_parts: list[str] = []
    if task_context:
        ctx_parts.append(f"[Task context and instruction]\n{task_context}")
    ctx_parts.extend(f"{a} = {_serialize_val(v)}" for a, v in arg_values.items())
    context_str = "\n".join(ctx_parts) if ctx_parts else "(none)"

    # Build targeted error feedback based on what went wrong:
    # - parse errors → fix the JSON format
    # - constraint failures → change the value to satisfy the condition
    error_str = ""
    if last_error:
        is_parse_error = last_error.startswith("Parse error:")
        if is_parse_error:
            error_lines = [
                f"Your previous response could not be parsed: {last_error}",
                "Fix the JSON format. Return ONLY a valid JSON object — no markdown, no extra text.",
                f"Required keys: {list(spec.output_names)}",
                f"Expected structure: {_json.dumps(example_obj)}",
            ]
        else:
            error_lines = [
                f"Your previous output was rejected because it violated the constraint.",
                f"Constraint: {spec.ensures_str}",
                f"Failure details: {last_error}",
                "Produce a new value that satisfies the constraint.",
            ]
        # For complex types, always show the field structure so the LLM knows
        # exactly what to fill in.
        for oname, otype in zip(spec.output_names, spec.output_type_strs):
            py_type = pyty_ctx.get(otype) or pyty_ctx.get(otype.replace("list[", "").rstrip("]"))
            if py_type is not None and hasattr(py_type, 'model_fields'):
                fields = {fn: str(fi.annotation) for fn, fi in py_type.model_fields.items()}
                error_lines.append(f"Type '{otype}' has these fields: {fields}")
        error_str = "\n".join(error_lines)

    # Call DSPy.  result_json is a str field (not dict) so ChatAdapter
    # extracts it reliably even with reasoning_effort / thinking tokens.
    predictor = _dspy.Predict(_LLMEvalSignature)
    if lm is not None:
        predictor = _dspy.Predict(_LLMEvalSignature, lm=lm)

    task_str = "\n".join(task_lines)
    pred = predictor(
        task=task_str,
        context=context_str,
        error_feedback=error_str,
        history=history,
    )

    # Append this turn to history for potential retry.
    history.messages.append({
        "error_feedback": error_str,
        **pred,
    })

    # Parse the JSON string returned by the LLM.
    raw_json_str = pred.result_json
    if isinstance(raw_json_str, str):
        raw_json_str = raw_json_str.strip()
        # Strip markdown code fences if present
        if raw_json_str.startswith("```"):
            lines = raw_json_str.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            raw_json_str = "\n".join(lines).strip()
    try:
        result_dict = _json.loads(raw_json_str) if isinstance(raw_json_str, str) else raw_json_str
        if not isinstance(result_dict, dict):
            # LLM returned a bare array — wrap in a dict for single-output case
            if isinstance(result_dict, list) and len(spec.output_names) == 1:
                result_dict = {spec.output_names[0]: result_dict}
            else:
                raise ValueError(f"Expected JSON object, got {type(result_dict).__name__}")
    except (_json.JSONDecodeError, ValueError) as parse_exc:
        raise ValueError(
            f"Failed to parse LLM output as JSON: {parse_exc}. "
            f"Raw output: {str(raw_json_str)[:200]!r}"
        )

    # Convert raw dict values to typed Python values.
    parsed: dict[str, Val] = {}
    for oname, osort, otype in zip(spec.output_names, spec.output_sorts, spec.output_type_strs):
        if oname not in result_dict:
            raise ValueError(
                f"Missing output field '{oname}' in LLM response. "
                f"Got keys: {list(result_dict.keys())}. "
                f"Expected keys: {list(spec.output_names)}."
            )
        raw_val = result_dict[oname]

        # Data model (dict → Python data model instance)
        if isinstance(raw_val, dict) and osort.kind() == z3.Z3_DATATYPE_SORT:
            py_type = pyty_ctx.get(otype) or pyty_ctx.get(osort.name())
            if py_type is not None:
                parsed[oname] = make_value_for(raw_val, py_type)
                continue

        # Primitives
        if osort == z3.StringSort():
            parsed[oname] = str(raw_val)
        elif osort == z3.IntSort():
            parsed[oname] = int(raw_val)
        elif osort == z3.RealSort():
            parsed[oname] = float(raw_val)
        elif osort == z3.BoolSort():
            parsed[oname] = bool(raw_val) if isinstance(raw_val, bool) else str(raw_val).lower() == "true"
        else:
            from soteria.utils.compile import from_z3, to_z3
            from soteria.utils.z3_types import is_list_sort, list_elem_sort
            # For list types, convert raw dict elements to data model instances
            # before Z3 conversion (LLM returns dicts, to_z3 expects models).
            if isinstance(raw_val, list) and is_list_sort(osort):
                elem_sort = list_elem_sort(osort)
                if elem_sort.kind() == z3.Z3_DATATYPE_SORT:
                    elem_type_name = elem_sort.name()
                    elem_py_type = pyty_ctx.get(elem_type_name)
                    if elem_py_type is not None:
                        coerced = []
                        for item in raw_val:
                            if isinstance(item, dict):
                                coerced.append(make_value_for(item, elem_py_type))
                            else:
                                coerced.append(item)
                        raw_val = coerced
            parsed[oname] = from_z3(to_z3(raw_val, osort), pyty_ctx)

    return parsed, history


# ===========================================================================
# LLM-Eval: legacy prompt construction and response parsing (llm_eval_fn)
# ===========================================================================

def _build_llm_eval_prompt(
    spec: 'LLMEvalSpec',
    arg_values: dict[str, Val],
    task_context: str | None = None,
) -> str:
    """Build the prompt sent to the LLM for an llm_eval transition."""
    from soteria.plan.transition import LLMEvalSpec

    lines: list[str] = []

    # Instruction
    if spec.hint:
        lines.append(f"Task: {spec.hint}")
        lines.append("")

    # Output specification
    if len(spec.output_names) == 1:
        oname = spec.output_names[0]
        otype = spec.output_type_strs[0]
        lines.append(f"Produce a single value of type `{otype}`.")
    else:
        lines.append("Produce values for the following variables:")
        for oname, otype in zip(spec.output_names, spec.output_type_strs):
            lines.append(f"  - {oname}: {otype}")

    # Task context and instruction (user's task description / preferences)
    if task_context:
        lines.append("")
        lines.append(f"[Task context and instruction]\n{task_context}")

    # Context — use JSON serialization for full structured data
    if arg_values:
        lines.append("")
        lines.append("Given context:")
        for aname, aval in arg_values.items():
            lines.append(f"  - {aname} = {_serialize_val(aval)}")

    # Constraints
    lines.append("")
    lines.append(f"Constraint: the output must satisfy: {spec.ensures_str}")

    return "\n".join(lines)


def _parse_llm_eval_response(
    raw: str,
    spec: 'LLMEvalSpec',
    pyty_ctx: dict[str, type],
    sort_ctx: dict[str, 'z3.SortRef'],
) -> dict[str, Val]:
    """Parse the LLM's raw text response into typed Python values.

    Uses the existing ``parse_expr`` / ``from_z3`` / ``make_value_for``
    pipeline from :mod:`soteria.utils.compile` so that all types
    (primitives, sequences, custom datatypes / data models, etc.)
    are handled uniformly.
    """
    from soteria.utils.compile import from_z3, to_z3, make_value_for
    from soteria.utils.expr_parser import parse_expr
    import json as _json

    raw = raw.strip()

    def _parse_single(raw_val: Any, sort: 'z3.SortRef', type_str: str) -> Val:
        """Convert a raw value (string or JSON-parsed) to a typed Python value."""
        # Data model (dict from JSON → Python data model instance)
        if isinstance(raw_val, dict) and sort.kind() == z3.Z3_DATATYPE_SORT:
            py_type = pyty_ctx.get(type_str) or pyty_ctx.get(sort.name())
            if py_type is not None:
                return make_value_for(raw_val, py_type)

        # Primitives: coerce directly without Z3 round-trip.
        if sort == z3.StringSort():
            return str(raw_val)
        if sort == z3.IntSort():
            return int(raw_val)
        if sort == z3.RealSort():
            return float(raw_val)
        if sort == z3.BoolSort():
            if isinstance(raw_val, bool):
                return raw_val
            return str(raw_val).strip().lower() == "true"

        # Complex types (sequences, dicts, custom datatypes, etc.).
        if isinstance(raw_val, str):
            # Parse as a DSL expression (e.g. "make_seq(1, 2, 3)").
            z3_val = parse_expr(raw_val.strip(), {}, sort_ctx)
            return from_z3(z3_val, pyty_ctx)
        # Already a parsed JSON value (list, dict, etc.) — convert via Z3.
        return from_z3(to_z3(raw_val, sort), pyty_ctx)

    if len(spec.output_names) == 1:
        oname = spec.output_names[0]
        osort = spec.output_sorts[0]
        otype = spec.output_type_strs[0]
        # For single output: if the sort is a datatype, try parsing as JSON first.
        if osort.kind() == z3.Z3_DATATYPE_SORT:
            try:
                obj = _json.loads(raw)
                return {oname: _parse_single(obj, osort, otype)}
            except (_json.JSONDecodeError, ValueError):
                pass
        return {oname: _parse_single(raw, osort, otype)}
    else:
        # Multi-output: parse JSON.
        # Strip markdown code fences if present.
        if raw.startswith("```"):
            lines = raw.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            raw = "\n".join(lines)

        obj = _json.loads(raw)
        result: dict[str, Val] = {}
        for oname, osort, otype in zip(spec.output_names, spec.output_sorts, spec.output_type_strs):
            if oname not in obj:
                raise ValueError(f"Missing output field '{oname}' in LLM response")
            result[oname] = _parse_single(obj[oname], osort, otype)
        return result


def _check_llm_eval_ensures(
    spec: 'LLMEvalSpec',
    parsed_values: dict[str, Val],
    arg_values: dict[str, Val],
    sort_ctx: dict[str, 'z3.SortRef'],
    sigma: dict[str, Val] | None = None,
    typing_ctx: dict[str, 'z3.SortRef'] | None = None,
) -> tuple[bool, str]:
    """Check the ensures postcondition against concrete values.

    Substitutes output variable names, arg variable names, and any
    remaining plan variables from *sigma* in the ensures expression,
    then checks tautology.

    Returns ``(True, "")`` on success, or ``(False, diagnostic)`` with
    a message identifying which top-level conjuncts failed.
    """
    from soteria.utils.compile import to_z3, check_tauto
    import z3

    subs: list[tuple[z3.ExprRef, z3.ExprRef]] = []
    seen: set[str] = set()

    # Substitute output variables
    for oname, osort in zip(spec.output_names, spec.output_sorts):
        if oname in parsed_values:
            subs.append((z3.Const(oname, osort), to_z3(parsed_values[oname], osort)))
            seen.add(oname)

    # Substitute arg variables (sorts are stored in spec.arg_sorts)
    for aname, asort in zip(spec.arg_names, spec.arg_sorts):
        if aname in arg_values:
            subs.append((z3.Const(aname, asort), to_z3(arg_values[aname], asort)))
            seen.add(aname)

    # Substitute remaining plan variables from sigma (e.g., plan inputs
    # referenced in the ensures clause but not in the llm_eval arg list).
    if sigma and typing_ctx:
        for vname, vsort in typing_ctx.items():
            if vname not in seen and vname in sigma:
                try:
                    subs.append((z3.Const(vname, vsort), to_z3(sigma[vname], vsort)))
                except (TypeError, ValueError):
                    pass  # skip if conversion fails

    result = z3.substitute(spec.ensures, *subs) if subs else spec.ensures
    if check_tauto(result):
        return True, ""

    # Collect failing top-level conjuncts from the Z3 AST.
    def _top_conjuncts(e: z3.ExprRef) -> list[z3.ExprRef]:
        if z3.is_and(e):
            out = []
            for c in e.children():
                out.extend(_top_conjuncts(c))
            return out
        return [e]

    # Pair Z3 conjuncts with the original DSL source clauses positionally.
    ensures_conjuncts = _top_conjuncts(spec.ensures)
    result_conjuncts = _top_conjuncts(result)

    # Split DSL source on top-level AND (respecting parenthesis depth).
    def _split_top_and(s: str) -> list[str]:
        parts, depth, start = [], 0, 0
        i = 0
        while i < len(s):
            ch = s[i]
            if ch in ('(', '['):
                depth += 1
            elif ch in (')', ']'):
                depth -= 1
            elif depth == 0 and s[i:i + 5] == ' AND ':
                parts.append(s[start:i].strip())
                i += 5
                start = i
                continue
            i += 1
        parts.append(s[start:].strip())
        return parts

    source_parts = _split_top_and(spec.ensures_str)

    failed = []
    for idx, c in enumerate(result_conjuncts):
        c_simple = z3.simplify(c)
        if z3.is_true(c_simple):
            continue
        if z3.is_false(c_simple) or not check_tauto(c):
            # Use the DSL source clause if available, else the Z3 expression
            if idx < len(source_parts):
                failed.append(source_parts[idx])
            else:
                failed.append(str(c_simple)[:200])
    if failed:
        diag = (
            f"Ensures constraint violated: {spec.ensures_str}\n"
            f"Failing sub-constraint(s):\n"
        )
        for fc in failed:
            diag += f"  - {fc}\n"
    else:
        diag = f"Ensures constraint violated: {spec.ensures_str}"
    return False, diag


# ===========================================================================
# Concrete z3 evaluation helpers
# ===========================================================================

def _eval_guard(
    guard: z3.BoolRef,
    sigma: ConcreteState,
    typing_ctx: dict[str, z3.SortRef],
) -> bool:
    """Evaluate guard φ concretely by substituting state variables with σ values."""
    from soteria.utils.compile import to_z3, check_tauto
    if z3.is_true(guard):
        return True
    subs = []
    for v, val in sigma.items():
        sort = typing_ctx.get(v)
        if sort is not None:
            subs.append((z3.Const(v, sort), to_z3(val, sort)))
    return check_tauto(z3.substitute(guard, *subs) if subs else guard)


def _check_pre(contract: ActionContract, V_bar: tuple[Val, ...]) -> bool:
    """Evaluate Pre_f(V̄) concretely."""
    from soteria.utils.compile import to_z3, check_tauto
    if z3.is_true(contract.pre):
        return True
    try:
        subs = [
            (p, to_z3(v, p.sort()))
            for p, v in zip(contract.params, V_bar)
        ]
    except (TypeError, ValueError) as exc:
        # Type mismatch between runtime value and expected parameter sort.
        logger.warning(f"[_check_pre] Type mismatch: {exc}")
        return False
    return check_tauto(z3.substitute(contract.pre, *subs))


def _last_child_error(child_trace: list[TraceEvent]) -> str | None:
    """Extract the last error message from a sub-plan's trace."""
    for ev in reversed(child_trace):
        if ev.error is not None:
            return ev.error
    return None


def _transition_provenance(
    tau: Transition, src_state_vars: set[str],
) -> tuple[dict[str, frozenset[str]], tuple[frozenset[str], ...]]:
    """Build provenance map and per-arg variable names for a transition.

    Returns ``(provenance, input_vars)`` where:

    * *provenance* maps each output variable to the set of input variable
      names it depends on (use-define + update dependency flows).
    * *input_vars* has one entry per action parameter: the set of
      variable names that argument references.
    """
    from soteria import RESULT_VAR_NAME
    from soteria.verify.language.pgraph import _free_vars

    # Per-arg variable names
    per_arg: list[frozenset[str]] = []
    all_arg_vars: set[str] = set()
    for i, arg in enumerate(tau.raw_args):
        names: set[str] = set()
        if isinstance(arg, Var):
            names.add(arg.name)
        elif isinstance(arg, z3.ExprRef):
            names = _free_vars(arg)
        elif i < len(tau.args) and isinstance(tau.args[i], z3.ExprRef):
            names = _free_vars(tau.args[i])
        per_arg.append(frozenset(names))
        all_arg_vars |= names

    result_var = tau.result_var_name()
    provenance: dict[str, frozenset[str]] = {}

    # 1. Use-Define: result_var depends on all arg vars
    provenance[result_var] = frozenset(all_arg_vars)

    # 2. Dependency flows from update expressions
    for uname, expr in tau.update.items():
        fv = _free_vars(expr)
        deps: set[str] = set()
        for v in fv:
            if v == RESULT_VAR_NAME:
                deps |= all_arg_vars
            elif v in src_state_vars:
                deps.add(v)
        provenance[uname] = frozenset(deps)

    return provenance, tuple(per_arg)


def _check_post(
    contract: ActionContract,
    V_bar: tuple[Val, ...],
    result: Val,
) -> bool:
    """Evaluate Post_f(V̄, r) concretely."""
    from soteria.utils.compile import to_z3, check_tauto
    if z3.is_true(contract.post):
        return True
    subs = [
        (p, to_z3(v, p.sort()))
        for p, v in zip(contract.params, V_bar)
    ]
    subs.append((contract.result, to_z3(result, contract.result.sort())))
    return check_tauto(z3.substitute(contract.post, *subs))


def _apply_update(
    sigma: ConcreteState,
    update: dict[str, z3.ExprRef],
    contract: ActionContract | None,
    result: Val,
    z3ty_ctx: dict[str, z3.SortRef],
    pyty_ctx: dict[str, type],
) -> ConcreteState:
    """
    Compute σ' = σ[δ] by evaluating the symbolic update expressions.

    For each (Var, z3_expr) in update, substitute the contract's result
    and params with concrete values, simplify, and convert back to Python.
    Variables not in update are carried forward from σ.
    """
    from soteria.utils.compile import eval_z3, to_z3
    new_sigma = dict(sigma)
    if not update:
        return new_sigma

    # Build substitution from contract params/result — only for variables
    # referenced in the update expressions (minimal substitution set).
    needed_vars: set[str] = set()
    for expr in update.values():
        for v in z3.z3util.get_vars(expr):
            needed_vars.add(str(v))
    needed_vars.discard("$__result__")  # handled separately below

    subs: list[tuple[z3.ExprRef, z3.ExprRef]] = []
    for (v, val) in sigma.items():
        if v not in needed_vars:
            continue
        sort = z3ty_ctx.get(v)
        if sort is not None:
            subs.append((z3.Const(v, sort), to_z3(val, sort)))
    if contract is not None:
        subs.append((Var.z3_var("$__result__", contract.result.sort()), to_z3(result, contract.result.sort())))

    for var, expr in update.items():
        evaluated = z3.substitute(expr, *subs) if subs else expr
        new_sigma[var] = eval_z3(z3.simplify(evaluated), pyty_ctx)

    return new_sigma


def _tool_result(result: Val) -> str:
    """Format a tool result as a message for the input queue."""
    return f"ToolResult({result!r})"
