"""
PGASWrapper — transforms an arbitrary agent into a plan-guarded agent.

The wrapper sits between an agent and its tools.  When the agent calls a tool
whose name matches a plan action, the wrapper:

  1. Checks the guard (transition enabled at the current plan state?).
  2. Checks the precondition (Pre_f(V̄) satisfied by the given arguments?).
  3. Applies the intervention policy (approval required?).
  4. Calls the underlying tool implementation.
  5. Checks the postcondition (Post_f(V̄, r) satisfied?).
  6. Advances the plan state (label, context).

Tools that do not match any plan action are forwarded unchanged.

Typical usage
-------------
    from anchor.api.wrapper import PGASWrapper, Tool, BaseAgent

    class MyAgent(BaseAgent):
        def __call__(self, prompt: str, tools: list[Tool]) -> Any:
            # call tools however the agent likes
            result = tools[0]("arg1", 42)
            return result

    wrapper = PGASWrapper(
        agent=MyAgent(),
        plan=plan,
        tools=[Tool("search", "Search the web", search_fn)],
    )
    run = wrapper.run(prompt="Find flights", context={"budget": 500})
    print(run.accepted, run.final_state, run.trace)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from anchor.plan.annotation import Rejected, approve
from anchor.plan.plan import Plan
from anchor.plan.transition import Context, Val, Var
from anchor.system import (
    PGAS,
    Rule,
    TraceEvent,
    _apply_update,
    _check_post,
)


# ---------------------------------------------------------------------------
# Tool abstraction
# ---------------------------------------------------------------------------

@dataclass
class Tool:
    """A named, callable tool that can be handed to an agent.

    Parameters
    ----------
    name : str
        Must match the action name declared in the plan for guardrails to apply.
    description : str
        Human-readable description exposed to the agent (and, for LLM agents,
        used to generate the system prompt / function schema).
    fn : Callable
        The underlying Python implementation.
    metadata : dict
        Framework-specific extras (e.g. JSON schema for OpenAI function calling,
        LangChain StructuredTool fields, etc.).
    """
    name: str
    description: str
    fn: Callable[..., Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class GuardrailViolation(Exception):
    """Raised when ``on_guardrail='error'`` and an action call is blocked.

    Blocked reasons include: guard not satisfied, precondition not satisfied,
    or approval rejected by the intervention policy.
    """
    def __init__(self, action: str, reason: str) -> None:
        self.action = action
        self.reason = reason
        super().__init__(f"Guardrail blocked {action!r}: {reason}")


class PostconditionViolation(Exception):
    """Raised when ``on_postcond_fail='halt'`` and a tool return violates Post_f.

    Faithful to PGAS Rule 3b (Post-Fail → Halt⊥).
    """
    def __init__(self, action: str, args: tuple[Val, ...], result: Any) -> None:
        self.action = action
        self.args = args
        self.result = result
        super().__init__(
            f"Postcondition violated for {action!r}: args={args!r}, result={result!r}"
        )


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class PGASResult:
    """Complete record of a plan-guarded agent run.

    Attributes
    ----------
    output : Any
        The value returned by ``agent(prompt, tools)``.
    accepted : bool
        True iff the plan was in an accepting state when the run ended.
    halted : bool
        True iff execution was terminated by a postcondition violation
        (Rule 3b: Post-Fail → Halt⊥).
    final_state : str
        Plan state label at end of execution.
    final_context : Context
        Variable bindings (σ) at end of execution.
    trace : list[TraceEvent]
        Ordered log of every rule that fired during the run.
    violations : list[str]
        Human-readable descriptions of all guardrail / postcondition
        violations that occurred.
    """
    output: Any
    accepted: bool
    halted: bool
    final_state: str
    final_context: Context
    trace: list[TraceEvent]
    violations: list[str]


# ---------------------------------------------------------------------------
# Agent protocol and optional base class
# ---------------------------------------------------------------------------

class AgentProtocol(Protocol):
    """Minimal interface an agent must satisfy to be used with PGASWrapper.

    The agent receives a task prompt and an ordered list of Tool objects
    (already guarded for plan actions), and returns its final answer.
    """
    def __call__(self, prompt: str, tools: list[Tool]) -> Any:
        """Run on *prompt* using *tools*; return the final answer."""
        ...


class BaseAgent(ABC):
    """Optional ABC for agents that want guaranteed interface compatibility."""

    @abstractmethod
    def __call__(self, prompt: str, tools: list[Tool]) -> Any:
        """Run on *prompt* using *tools*; return the final answer."""
        ...


# ---------------------------------------------------------------------------
# Mutable per-run state
# ---------------------------------------------------------------------------

@dataclass
class _RunState:
    """Mutable PGAS execution state shared across all guarded tool calls."""
    label: str
    context: Context
    trace: list[TraceEvent]
    violations: list[str]
    halted: bool = False


# ---------------------------------------------------------------------------
# PGASWrapper
# ---------------------------------------------------------------------------

class PGASWrapper:
    """Wraps an arbitrary agent with PGAS plan guardrails.

    Parameters
    ----------
    agent : AgentProtocol
        The agent to wrap.  Must be callable as ``agent(prompt, tools) -> Any``.
    plan : Plan
        The PGAS plan to enforce.
    tools : list[Tool] | None
        Tool implementations available to the agent.  Those whose ``name``
        matches a plan action are guarded; the rest pass through unchanged.
        Provide either *tools* or *eval_action*, but not both.
    eval_action : Callable | None
        Alternative to *tools*: a function
        ``(action: str, args: tuple) -> (result | None, error | None)``
        used to execute plan actions.  Non-plan tools must be provided via
        *extra_tools* in ``run()`` when using this form.
    policy : Callable | None
        Intervention policy α : (label, action, args) → Ann.
        Defaults to always-Auto (no approval required).
    on_guardrail : "log" | "error"
        Response when a tool call is blocked (guard, precondition, or approval).
        ``"log"``   — return an explanatory string to the agent (may retry).
        ``"error"`` — raise :exc:`GuardrailViolation`.
        Default: ``"log"``.
    on_postcond_fail : "halt" | "log"
        Response when a postcondition is violated.
        ``"halt"`` — raise :exc:`PostconditionViolation` (PGAS Rule 3b).
        ``"log"``  — record the violation and return the result anyway.
        Default: ``"halt"``.
    force_var_args : bool
        When True, string arguments that start with ``$`` are treated as
        variable references: ``"$x"`` becomes ``Var("x")``, resolved against
        the current context σ before execution.  This enables strict
        pattern-matching against the plan's declared transition args
        (``strict_match=True``), so the agent must explicitly name plan
        variables (e.g. ``"$budget"``) rather than pass raw values.
        Arguments that do not start with ``$`` are always treated as literals.
        Note: ``"$__result__"`` is a reserved sentinel — do not use it as a
        variable name.
        Default: ``False`` (arity-only matching; agent passes concrete values).
    """

    def __init__(
        self,
        agent: AgentProtocol,
        plan: Plan,
        tools: list[Tool] | None = None,
        eval_action: Callable[[str, tuple[Val, ...]], tuple[Val | None, str | None]] | None = None,
        policy: Callable[[str, str, tuple[Val, ...]], Any] | None = None,
        on_guardrail: str = "log",
        on_postcond_fail: str = "halt",
        force_var_args: bool = False,
    ) -> None:
        if tools is None and eval_action is None:
            raise ValueError("Provide either 'tools' or 'eval_action'.")
        self.agent = agent
        self.plan = plan
        self.policy = policy or _auto_policy
        self.on_guardrail = on_guardrail
        self.on_postcond_fail = on_postcond_fail
        self.force_var_args = force_var_args

        # Build name → Tool map and eval_action
        self._tool_map: dict[str, Tool] = {t.name: t for t in (tools or [])}
        self._eval_action = eval_action or self._tool_map_eval

        self._pgas = PGAS(
            plan=plan,
            policy=self.policy,
            parse_call=lambda x: None,        # unused in tool-calling mode
            eval_action=self._eval_action,
            err_tool_call=lambda f, a, e: e,  # unused in tool-calling mode
            err_guard=lambda f, v: str(v),    # unused in tool-calling mode
            continue_prompt=lambda l, s: "",  # unused in tool-calling mode
        )

    # ------------------------------------------------------------------
    # Public run interface
    # ------------------------------------------------------------------

    def run(
        self,
        prompt: str,
        context: Context | None = None,
        extra_tools: list[Tool] | None = None,
    ) -> PGASResult:
        """Run the agent with PGAS guardrails active.

        Parameters
        ----------
        prompt : str
            Task description passed directly to the agent.
        context : dict | None
            Initial variable values merged into the plan's initial context.
            Keys must match variable names declared in the plan.
        extra_tools : list[Tool] | None
            Additional tools for the agent beyond those provided at construction.
            These pass through without guardrails if their name is not a plan action.

        Returns
        -------
        PGASResult
        """
        # Initialise execution state
        sigma: Context = dict(self.plan.initial_context)
        if context:
            sigma.update(context)
        state = _RunState(
            label=self.plan.initial_label,
            context=sigma,
            trace=[],
            violations=[],
        )

        # Guarded tools for every plan action
        guarded: list[Tool] = [
            self._make_guarded_tool(action, state)
            for action in sorted(self.plan.actions)
        ]

        # Pass-through: tools not in the plan
        passthrough: list[Tool] = [
            t for t in self._tool_map.values()
            if t.name not in self.plan.actions
        ]
        if extra_tools:
            passthrough += [t for t in extra_tools if t.name not in self.plan.actions]

        output: Any = None
        halted = False
        try:
            output = self.agent(prompt, guarded + passthrough)
        except PostconditionViolation:
            halted = True

        return PGASResult(
            output=output,
            accepted=state.label in self.plan.accepting,
            halted=halted,
            final_state=state.label,
            final_context=dict(state.context),
            trace=list(state.trace),
            violations=list(state.violations),
        )

    # ------------------------------------------------------------------
    # Tool wrapping
    # ------------------------------------------------------------------

    def _make_guarded_tool(self, action: str, state: _RunState) -> Tool:
        """Return a Tool whose fn enforces PGAS guardrails before delegating."""
        pgas             = self._pgas
        plan             = self.plan
        policy           = self.policy
        eval_action      = self._eval_action
        on_guardrail     = self.on_guardrail
        on_postcond_fail = self.on_postcond_fail
        force_var_args   = self.force_var_args

        original    = self._tool_map.get(action)
        description = original.description if original else f"Plan action: {action}"

        def guarded(*args: Any) -> Any:
            # Hard stop: a previous postcondition violation halted execution
            if state.halted:
                raise PostconditionViolation(action, tuple(args), None)

            label = state.label
            sigma = state.context

            # Rule 4 — Drop: agent calls a tool while already in accepting state
            if label in plan.accepting:
                state.trace.append(TraceEvent(
                    rule=Rule.DROP, src_label=label, action=action,
                ))
                return f"Dropped: already at accepting state {label!r}"

            contract = plan.contracts.get(action)

            # Rules 2 / 2a — check guard, precondition, find enabled transition.
            # force_var_args=True : string args that match σ keys become Var refs,
            #   enabling strict pattern-match against the transition's declared args.
            # force_var_args=False: arity-only match; agent passes concrete values.
            if force_var_args:
                call_args: tuple = tuple(
                    Var(a[1:]) if isinstance(a, str) and a.startswith("$") else a
                    for a in args
                )
                enabled = pgas.enabled(label, sigma, action, call_args, strict_match=True)
            else:
                call_args = tuple(args)
                enabled = pgas.enabled(label, sigma, action, call_args, strict_match=False)

            if isinstance(enabled, str):
                return _handle_guardrail(
                    state, label, action, call_args, enabled, on_guardrail
                )
            tau, V_bar = enabled[0]  # resolved concrete values

            # Rule 2 — Invoke: transition matched
            state.trace.append(TraceEvent(
                rule=Rule.INVOKE, src_label=label, action=action, args=V_bar,
            ))

            # Intervention policy
            ann = policy(label, action, V_bar)
            approval = approve(ann, action, V_bar)
            if isinstance(approval, Rejected):
                reason = approval.reason
                state.trace.append(TraceEvent(
                    rule=Rule.CALL_REJECTED, src_label=label,
                    action=action, args=V_bar, error=reason,
                ))
                state.violations.append(f"REJECTED [{action}]: {reason}")
                if on_guardrail == "error":
                    raise GuardrailViolation(action, reason)
                return f"REJECTED [{action}]: {reason}"

            # Execute
            result, error = eval_action(action, V_bar)
            if error is not None:
                state.trace.append(TraceEvent(
                    rule=Rule.EXEC_FAIL, src_label=label,
                    action=action, args=V_bar, error=error,
                ))
                return f"EXEC_ERROR [{action}]: {error}"

            # Postcondition Post_f(V̄, r)
            if contract is not None and not _check_post(contract, V_bar, result):
                state.trace.append(TraceEvent(
                    rule=Rule.POST_FAIL, src_label=label,
                    action=action, args=V_bar, result=result,
                ))
                msg = f"POSTCOND_FAIL [{action}]: args={V_bar}, result={result!r}"
                state.violations.append(msg)
                if on_postcond_fail == "halt":
                    state.halted = True
                    raise PostconditionViolation(action, V_bar, result)
                return result  # on_postcond_fail == "log"

            # Rule 3 — Call: success, advance state
            new_sigma = _apply_update(sigma, tau.update, contract, V_bar, result)
            state.trace.append(TraceEvent(
                rule=Rule.CALL, src_label=label, dst_label=tau.dst,
                action=action, args=V_bar, result=result,
            ))
            state.label  = tau.dst
            state.context = new_sigma
            return result

        return Tool(name=action, description=description, fn=guarded)

    # ------------------------------------------------------------------
    # eval_action built from tool map
    # ------------------------------------------------------------------

    def _tool_map_eval(
        self,
        action: str,
        args: tuple[Val, ...],
    ) -> tuple[Val | None, str | None]:
        tool = self._tool_map.get(action)
        if tool is None:
            return None, f"No callable registered for action {action!r}"
        try:
            return tool.fn(*args), None
        except Exception as exc:
            return None, str(exc)


# ---------------------------------------------------------------------------
# Default intervention policy
# ---------------------------------------------------------------------------

def _auto_policy(label: str, action: str, args: tuple[Val, ...]) -> Any:
    """Always-Auto intervention: no approval gate."""
    from anchor.plan.annotation import Auto
    return Auto()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _handle_guardrail(
    state: _RunState,
    label: str,
    action: str,
    V_bar: tuple[Val, ...],
    reason: str,
    on_guardrail: str,
) -> str:
    """Record a guardrail event and raise or return based on *on_guardrail*."""
    state.trace.append(TraceEvent(
        rule=Rule.INVOKE_GUARDRAIL, src_label=label,
        action=action, args=V_bar, error=reason,
    ))
    msg = f"GUARDRAIL [{action}]: {reason}"
    state.violations.append(msg)
    if on_guardrail == "error":
        raise GuardrailViolation(action, reason)
    return msg
