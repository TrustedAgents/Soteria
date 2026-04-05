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


@dataclass(frozen=True)
class TraceEvent:
    """One logged step: which rule fired and relevant runtime data.

    Provenance fields (populated for CALL / POST_FAIL rules):
      provenance  — maps each output variable to the set of input variable
                    names it depends on (use-define + update dependency flows).
      input_vars  — maps each parameter index to the set of variable names
                    used by that argument (for precise InputOf resolution).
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

    plan_registry: Any = None  # Optional PlanRegistry for hierarchical plans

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
        # if f not in self.plan.actions:
        #     return f"Action {f!r} not in plan actions {self.plan.actions}"

        contract = self.plan.contracts.get(f)
        state = self.plan.states.get(label, {})
        result = []

        # Resolve V̄ = [q]v̄
        V_bar = resolve_args(v_bar, sigma, self.plan.typing_ctx[label], self.tool_registry.nominal_pyty_ctx, self.plan.sort_ctx)
        if V_bar is None:
            return f"{v_bar} is not defined in current context [{sigma.keys()}]"

        # Check precondition Pre_f(V̄)
        if contract is not None and not _check_pre(contract, V_bar):
            return f"Precondition for action {f!r} not satisfied by arguments {V_bar}"

        # print(label, f, v_bar)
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
                f"{len(v_bar)} arg(s) at state {label!r}"
                f"Reasons:\n  " + "\n  ".join(f"{k}: {v}" for k, v in reasons.items())
            )

        return result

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

            # Rule 3c: Exec-Fail
            if error is not None:
                logger.warning(f"[Rule 3c] Exec-Fail  {_fmt_call(f, V_bar)}  error={_fmt(error)}")
                err_msg = self.err_tool_call(f, V_bar, error)
                if delta.correction is not None:
                    err_msg = f"{delta.correction} {err_msg}"
                return _next(
                    TraceEvent(
                        rule=Rule.EXEC_FAIL, src_label=label,
                        action=f, args=V_bar, error=error,
                    ),
                    new_pending=None,
                    new_in=[err_msg] + In,
                )

            # Check postcondition
            contract = self.plan.contracts.get(f)
            prov, prov_input_vars = _transition_provenance(tau, set(sigma.keys()))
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
        max_repeated_errors: int = 5,
    ) -> tuple[SystemConfig | Halt, list[TraceEvent]]:
        """
        Repeatedly apply step() until acceptance, halting, or Halt⊥,
        up to *max_steps*.

        Parameters
        ----------
        on_step : callable, optional
            Invoked with the new config after every successful step.
            Useful for synchronising external state (e.g. an agent's
            current-label tracker) during sub-plan execution.
        max_repeated_errors : int
            If any single error message is seen more than this many
            times, abort with a RuntimeError.  Set to 0 to disable.
        """
        error_counts: dict[str, int] = {}
        for _ in range(max_steps):
            if self.is_accepting(config) or self.is_halting(config):
                return config, config.trace
            result = self.step(config)
            if isinstance(result, Halt):
                return result, result.trace
            config = result
            if on_step is not None:
                on_step(config)
            # Check for repeated errors
            if max_repeated_errors > 0 and config.trace:
                last = config.trace[-1]
                if last.error is not None:
                    error_counts[last.error] = error_counts.get(last.error, 0) + 1
                    if error_counts[last.error] > max_repeated_errors:
                        raise RuntimeError(
                            f"Repeated error ({error_counts[last.error]}x): {last.error}"
                        )
        raise RuntimeError(f"Exceeded max_steps={max_steps} without termination")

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
        from anchor.utils.compile import to_z3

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
            saved_agent_state = (agent.plan, agent.current_label, agent.context)
            agent.plan = sub_plan
            agent.current_label = sub_plan.initial_label
            agent.context = dict(sub_inputs)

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
                agent.plan, agent.current_label, agent.context = saved_agent_state
        logger.info(
            f"[Sub-plan] Exiting '{name}'  "
            f"terminal={'Halt⊥' if isinstance(result_config, Halt) else result_config.plan_id.label}"
        )

        # --- Halt⊥ in child → propagate as execution error ------------
        if isinstance(result_config, Halt):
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

        return None, f"Sub-plan '{name}' did not reach a terminal state", child_trace


# ===========================================================================
# Concrete z3 evaluation helpers
# ===========================================================================

def _eval_guard(
    guard: z3.BoolRef,
    sigma: ConcreteState,
    typing_ctx: dict[str, z3.SortRef],
) -> bool:
    """Evaluate guard φ concretely by substituting state variables with σ values."""
    from anchor.utils.compile import to_z3, check_tauto
    if z3.is_true(guard):
        return True
    subs = []
    for v, val in sigma.items():
        sort = typing_ctx[v]
        subs.append((z3.Const(v, sort), to_z3(val, sort)))
    return check_tauto(z3.substitute(guard, *subs) if subs else guard)


def _check_pre(contract: ActionContract, V_bar: tuple[Val, ...]) -> bool:
    """Evaluate Pre_f(V̄) concretely."""
    from anchor.utils.compile import to_z3, check_tauto
    if z3.is_true(contract.pre):
        return True
    subs = [
        (p, to_z3(v, p.sort()))
        for p, v in zip(contract.params, V_bar)
    ]
    return check_tauto(z3.substitute(contract.pre, *subs))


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
    from anchor import RESULT_VAR_NAME
    from anchor.verify.language.pgraph import _free_vars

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
    from anchor.utils.compile import to_z3, check_tauto
    """Evaluate Post_f(V̄, r) concretely."""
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
    from anchor.utils.compile import from_z3, to_z3
    new_sigma = dict(sigma)
    if not update:
        return new_sigma

    # Build substitution from contract params/result
    subs: list[tuple[z3.ExprRef, z3.ExprRef]] = []
    for (v, val) in sigma.items():
        sort = z3ty_ctx[v]
        subs.append((z3.Const(v, sort), to_z3(val, sort)))
    subs.append((Var.z3_var("$__result__", contract.result.sort()), to_z3(result, contract.result.sort())))

    for var, expr in update.items():
        evaluated = z3.substitute(expr, *subs) if subs else expr
        new_sigma[var] = from_z3(z3.simplify(evaluated), pyty_ctx)

    return new_sigma


def _tool_result(result: Val) -> str:
    """Format a tool result as a message for the input queue."""
    return f"ToolResult({result!r})"
