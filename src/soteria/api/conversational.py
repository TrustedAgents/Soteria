"""SoteriaAgent — generic plan-guarded conversational agent.

Provides per-sub-goal planning and PGAS execution in a step-and-yield
pattern.  The agent identifies sub-goals from user messages, generates
and verifies a small plan for each, and executes it via PGAS — yielding
tool calls back to the caller whenever external execution is needed.

This module is framework-agnostic: it defines a generic response type
(:class:`AgentResponse`) and delegates message-format translation to
subclasses or wrappers (e.g. a tau2-bench adapter).
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Literal

from loguru import logger

from soteria.api.agent import (
    AgentLoop,
    Telemetry,
    Timer,
    _ExecutorAgent,
    _var_aware_parse_call,
)
from soteria.api.executor import Executor, PVSGExecutor
from soteria.plan.annotation import Auto
from soteria.plan.plan import Plan
from soteria.plan.transition import Val
from soteria.system import PGAS, Halt, Rule, SystemConfig, TraceEvent
from soteria.utils.compile import PlanRegistry, ToolRegistry
from soteria.utils.exceptions import VerificationError
from soteria.verify.language.core import Spec


# ---------------------------------------------------------------------------
# Step-and-yield sentinel
# ---------------------------------------------------------------------------

class _ToolCallYield(Exception):
    """Raised inside ``eval_action`` to suspend PGAS and yield the pending
    tool call back to the caller."""

    def __init__(self, action: str, args: tuple[Val, ...]) -> None:
        self.action = action
        self.args = args


class _FollowUp(str):
    """Sentinel returned by ``_extract_subgoal`` when the sub-goal is
    identified but not ready — the string value is a follow-up question
    to ask the user for missing information."""
    pass


@dataclass
class _ConditionalSubgoal:
    """A sub-goal with an optional fallback action.

    Represents user requests like "do X, but if not possible then do Y".
    When the primary sub-goal halts, the fallback (if present) is attempted.
    """
    primary: str
    fallback: str | None = None
    fallback_condition: str | None = None  # e.g., "cannot remove passenger"
    user_preferences: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Arg format bridging
# ---------------------------------------------------------------------------

def positional_to_named(
    action: str,
    args: tuple[Val, ...],
    tool_registry: ToolRegistry,
) -> dict[str, Any]:
    """Convert PGAS positional args to a named-args dict.

    Raises :class:`ValueError` if the number of args doesn't match
    the tool's parameter count.
    """
    tool_def = tool_registry.defs.get(action)
    if tool_def is None:
        raise ValueError(f"Unknown tool: {action}")
    params = tool_def.parameters
    if len(args) != len(params):
        raise ValueError(
            f"Arity mismatch for {action}: expected {len(params)} args "
            f"({', '.join(p.name for p in params)}), got {len(args)}"
        )
    return {param.name: args[i] for i, param in enumerate(params)}


def named_to_positional(
    action: str,
    kwargs: dict[str, Any],
    tool_registry: ToolRegistry,
) -> tuple[Val, ...]:
    """Convert a named-args dict to PGAS positional args.

    Raises :class:`ValueError` if required parameters are missing or
    unknown keys are present.
    """
    tool_def = tool_registry.defs.get(action)
    if tool_def is None:
        raise ValueError(f"Unknown tool: {action}")
    params = tool_def.parameters
    expected = {p.name for p in params}
    provided = set(kwargs.keys())
    missing = expected - provided
    if missing:
        raise ValueError(
            f"Missing required args for {action}: {sorted(missing)}"
        )
    unknown = provided - expected
    if unknown:
        raise ValueError(
            f"Unknown args for {action}: {sorted(unknown)}. "
            f"Expected: {sorted(expected)}"
        )
    return tuple(kwargs[p.name] for p in params)


# ---------------------------------------------------------------------------
# Generic response types
# ---------------------------------------------------------------------------

class AgentResponseKind(str, Enum):
    """Discriminator for :class:`AgentResponse`."""
    TEXT = "text"
    TOOL_CALL = "tool_call"
    ESCALATE = "escalate"


@dataclass
class AgentResponse:
    """Framework-agnostic response from the agent.

    Exactly one of *text* or *tool_call* semantics is active per instance:

    * ``kind == TEXT``: *text* is the agent's reply to the user.
    * ``kind == TOOL_CALL``: *tool_name*, *tool_args*, *tool_call_id* describe
      the tool invocation that the caller must execute and feed back.
    """
    kind: AgentResponseKind
    text: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_call_id: str | None = None


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

@dataclass
class ContextEntry:
    """A variable in the cross-subgoal execution context.

    Attributes
    ----------
    value : Any
        The concrete Python value.
    tag : ``"auto_lookup"`` | ``"execution"`` | ``"pvsg_result"``
        How this entry was produced — auto-lookup (read-only pre-planning
        lookup), execution (plan PGAS execution), or pvsg_result (PVSG step).
    provenance : frozenset[str]
        Source variable names this entry derives from (matches the
        ``TraceEvent.provenance`` representation).
    action : str | None
        The tool/action name that last produced this value (if known).
    subgoal_index : int
        Which subgoal produced this entry (0-based). Used to scope
        context visibility across subgoals.
    """
    value: Any
    tag: Literal["auto_lookup", "execution"]
    provenance: frozenset[str] = frozenset()
    action: str | None = None
    subgoal_index: int = 0


@dataclass
class SoteriaAgentState:
    """Mutable state carried across conversational turns."""

    # System instruction (set once at init, includes policy)
    system_prompt: str = ""

    # Conversation history (stored as plain dicts for framework independence)
    messages: list[dict[str, Any]] = field(default_factory=list)

    # Execution mode
    mode: Literal["conversation", "executing"] = "conversation"

    # Active PGAS execution (only set during "executing" mode)
    pgas: PGAS | None = None
    pgas_config: SystemConfig | None = None
    executor_agent: _ExecutorAgent | None = None
    plan: Plan | None = None

    # Pending tool call waiting for external result
    pending_action: str | None = None
    pending_args: tuple[Val, ...] | None = None
    pending_tool_call_id: str | None = None

    # Stored deferred eval_action closure (re-installed after tool result)
    deferred_eval_action: Any = None

    # Trace accumulation across sub-goals
    accumulated_trace: list[TraceEvent] = field(default_factory=list)
    # Incremental provenance graph — updated as trace events are
    # appended.  Used to compute precise per-variable provenance
    # at plan init time (which lookup results each variable derives from).
    provenance_graph: Any = field(default_factory=lambda: _make_provenance())
    subgoal_count: int = 0

    # Execution context carried across sub-goals.  After each sub-goal
    # completes, the final PGAS variable bindings (sigma) are merged in
    # so that subsequent plans can reference previously looked-up data
    # (e.g., user details, reservation objects).
    execution_context: dict[str, ContextEntry] = field(default_factory=dict)

    # Tracks completed read-only lookups to avoid redundant calls.
    # Each entry is "tool_name:{json args}".  Reset after plan
    # execution since writes may invalidate cached reads.
    completed_lookups: set[str] = field(default_factory=set)

    # Consecutive stall counter — incremented on follow-up or plan
    # failure, reset on successful plan execution.  When this exceeds
    # ``max_consecutive_stalls`` the agent escalates to a human.
    consecutive_stalls: int = 0

    # Telemetry
    telemetry: Telemetry = field(default_factory=Telemetry)

    # Set when a terminal action (e.g. transfer_to_human_agents) has
    # been executed.  Once True, no further sub-goals are processed.
    terminated: bool = False

    # Replan state (per sub-goal, reset at sub-goal boundaries)
    replan_count: int = 0
    global_replan_count: int = 0
    error_counts: dict[str, int] = field(default_factory=dict)
    current_subgoal: str | None = None
    write_cache: list[tuple] = field(default_factory=list)
    last_trajectory_replay: Any = None

    # Pending sub-goals queue for multi-step requests.
    # When a user makes a complex request like "do X, then Y", the
    # remaining sub-goals are queued here.
    pending_subgoals: list[_ConditionalSubgoal] = field(default_factory=list)

    # Completed sub-goal descriptions — prevents re-identification.
    completed_subgoals: list[str] = field(default_factory=list)

    # Active conditional sub-goal (has fallback if primary fails)
    active_conditional: _ConditionalSubgoal | None = None

    # User preferences extracted from conversation (e.g., preferred
    # payment method, refund preferences, cabin preferences)
    user_preferences: dict[str, Any] = field(default_factory=dict)

    # Debug: per-subgoal snapshots of (execution_context, trajectory_replay)
    # taken after each subgoal completes.  Deep-copied so mutations to the
    # live state don't affect snapshots.  Only populated when
    # ``SoteriaAgent.debug_snapshots`` is True.
    subgoal_snapshots: list[tuple[dict[str, ContextEntry], Any]] = field(default_factory=list)

    # Per-turn wall-clock timer (started at subgoal planning, stopped at _clear_pgas)
    _turn_timer: Timer | None = None

    # Internal error tracking — counts unexpected exceptions caught by the
    # broad except clause in _plan_and_execute.  Surfaced in telemetry so
    # evaluation scripts can distinguish internal crashes from agent failures.
    internal_error_count: int = 0
    internal_error_messages: list[str] = field(default_factory=list)

    # Persistent spec guard for pre-execution checks (prefetch lookups).
    # Lives across sub-goals; its trace mirrors accumulated_trace.
    spec_guard: Any = None            # SpecGuard instance

    # -- PVSG mode fields (only used when execution_mode == "pvsg") --
    pvsg_spec_guard: Any = None       # SpecGuard instance
    pvsg_executor: Any = None         # PVSGExecutor instance
    pvsg_worklist: Any = None         # Worklist instance
    pvsg_task_objective: str = ""
    pvsg_partial_result: Any = None   # PartialVerificationResult
    pvsg_named_args: dict[str, Any] = field(default_factory=dict)
    pvsg_rejection_count: int = 0
    pvsg_action_call_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    pvsg_pending_feedback: str = ""
    pvsg_in_recovery: bool = False
    pvsg_recovery_violations: list = field(default_factory=list)
    pvsg_recovery_iteration: int = 0


# Number of consecutive text-only (Rule.STEP) outputs before the agent
# considers the executor stuck and surfaces the text to the caller.
_TEXT_STEP_THRESHOLD = 5

# Maximum number of read-only tool lookups the response agent can chain
# in a single turn before falling through to the planner.
_MAX_READ_ONLY_LOOKUPS = 5

# ---------------------------------------------------------------------------
# SoteriaAgent
# ---------------------------------------------------------------------------

_DEFAULT_SYSTEM_PROMPT = """\
You are a service agent following domain policy.
In each turn you can either send a message to the user or make a tool call.
You cannot do both at the same time.

When a user makes a request, identify the specific sub-goal (e.g., cancel a
reservation, modify a flight, check status) and state it clearly so the
planning system can generate a verified plan for it.

Always follow the policy. Always make sure you generate valid JSON only.

<policy>
{policy}
</policy>
"""

_SUBGOAL_EXTRACTION_INSTRUCTIONS = """\
Given the conversation so far and the available tools:

1. Identify the user's current sub-goal — a specific request that requires
   tool calls to fulfill.
2. Decide whether there is enough information to BEGIN working on it.
   A sub-goal is "ready" when the user has provided enough concrete values
   (user ID, reservation ID, dates, etc.) to start working. If a value
   can be looked up via a tool (e.g., user details, reservation details,
   payment methods), the sub-goal IS ready — the agent will look it up.
   Only set is_ready to False when the user's request is fundamentally
   ambiguous and no tool can resolve the ambiguity.
3. Set is_actionable to False if there is no clear request that needs
   tool calls (e.g., just chatting, asking a general question, or
   providing information in response to a follow-up).
4. Look for CONDITIONAL requests like "if X fails, do Y" or "if not possible,
   then do Z". If found, set has_fallback to True and describe the fallback
   action in fallback_subgoal and the condition that triggers it in
   fallback_condition.
5. Extract any USER PREFERENCES mentioned (e.g., "use original payment method",
   "prefer the cheaper option", "expedited shipping"). Return these as a JSON dict
   in user_preferences_json.
6. If there are ADDITIONAL INDEPENDENT sub-goals (e.g., "cancel reservation A AND
   cancel reservation B", "first do X, then do Y on a DIFFERENT reservation"),
   list them in additional_subgoals_json as a JSON array.
   - INDEPENDENT = each can be planned and executed separately
   - NOT independent = sequential steps on the SAME object (e.g., "upgrade THEN
     cancel the same reservation" → ONE sub-goal handled by a single plan)
   - Multiple reservations → each reservation's operation = one sub-goal each

IMPORTANT for follow_up: If is_ready is False, provide a natural, user-friendly
clarifying question. NEVER mention internal tools, system capabilities, or
technical details. Ask only for the specific information you need from the user.
Bad: "The available tools do not include a balance lookup."
Good: "Could you provide your reservation ID so I can look into that?"

Include all relevant details provided so far in the sub-goal description.

IMPORTANT:
- Do NOT identify a sub-goal that is already in completed_subgoals.
- Do NOT add to additional_subgoals_json any sub-goal already in
  completed_subgoals or pending_subgoals.
"""

_TEXT_REPLY_INSTRUCTIONS = """\
You are a service agent. Generate a helpful reply to the user
based on the conversation. If the user's request is unclear, ask for
clarification. If there's nothing more to do, politely wrap up the
conversation.
"""

_COMBINED_ROUTE_AND_EXTRACT_INSTRUCTIONS = """\
You are a service agent. Given the conversation, the known context from
previous actions, and the available tools, decide which of these applies:

1. **can_answer**: The user's message can be answered from known context alone
   (asking about previous results, clarification, greeting, thanks).
   Set can_answer=True and provide reply.  Leave all sub-goal fields empty.

2. **needs_action**: The user is requesting a NEW action requiring tool calls.
   Set can_answer=False (leave reply empty) and fill in all sub-goal fields:
   - subgoal: specific description of what needs to be done
   - is_actionable: True if the request requires tool calls (not just chat)
   - is_ready: True if enough concrete info to start calling tools.
     If a value can be looked up via a tool (user details, reservation
     details, payment methods), treat as ready — the agent will look it up.
     Only False when fundamentally ambiguous and no tool can resolve it.
   - follow_up: if not ready, a natural user-friendly clarifying question.
     NEVER mention tools, system capabilities, or technical details.
   - has_fallback: True if the user said "if X fails, do Y"
   - fallback_subgoal: the fallback action description (empty if no fallback)
   - fallback_condition: when to trigger fallback (empty if no fallback)
   - user_preferences_json: JSON dict of user preferences mentioned
   - additional_subgoals_json: JSON array of additional INDEPENDENT requests.
     INDEPENDENT = operations on DIFFERENT objects that can be planned separately
     (e.g., cancel reservation A AND cancel reservation B → two sub-goals).
     NOT independent = sequential steps on the SAME object (e.g., upgrade then
     cancel the SAME reservation → ONE sub-goal, one plan handles both steps).
     Check completed_actions before queuing — do not re-request actions
     whose effects are already visible.

(The domain policy is provided in the system prompt above.)
"""

_ARTICULATE_RESPONSE_INSTRUCTIONS = """\
You are a service agent. Based on the actions performed and their
results, generate a concise response to the user.

- The "Executor conclusion" section (if present) is AUTHORITATIVE — it
  reflects the system's final determination after examining tool results
  against policy.  Your response MUST be consistent with this conclusion.
  Do not contradict it or draw independent conclusions from raw tool results.
- Describe what was accomplished or what information was found.
- Reference specific results from the actions (e.g., confirmation numbers,
  status changes, amounts).
- Do not speculate beyond what the action results show.
- If no meaningful actions were performed, respond based on conversation context.
- End with a brief offer to help further.

<policy>
{policy}
</policy>
"""

_READ_ONLY_LOOKUP_INSTRUCTIONS = """\
You are a service agent. Given the conversation and what you already know,
determine if you can answer the user's latest message.

If you CAN answer from the known context, set needs_lookup to False and
write your reply.

If you NEED additional data to answer, set needs_lookup to True and specify
which read-only tool to call with what arguments.  You may ONLY call tools
from the available_tools list — these are read-only lookup tools that do not
modify any data.

If the user is requesting an ACTION that modifies data (modify, cancel,
book, update, send), set needs_lookup to False and leave reply empty —
actions that change state require planning and cannot be done here.

<policy>
{policy}
</policy>
"""


class SoteriaAgent:
    """Plan-guarded conversational agent.

    Framework-agnostic core that:
    - Identifies sub-goals from user messages
    - Generates and verifies a small plan per sub-goal via Soteria's Planner
    - Executes the plan via PGAS, yielding tool calls as :class:`AgentResponse`

    Subclasses or wrappers translate between the generic
    :class:`AgentResponse` and framework-specific message types.
    """

    def __init__(
        self,
        *,
        tool_registry: ToolRegistry,
        plan_registry: PlanRegistry,
        domain_policy: str,
        specs: list[Spec] | None = None,
        policy_desc: str | None = None,
        planner_lm: Any | None = None,
        executor_lm: Any | None = None,
        decomposer_lm: Any | None = None,
        use_decomposer: bool = False,
        plan_retries: int = 5,
        unrolling_bound: int = 2,
        external_tool_names: set[str] | None = None,
        max_consecutive_stalls: int = 5,
        enable_replan: bool = False,
        max_replans: int = 3,
        max_global_replans: int = 10,
        terminal_actions: set[str] | None = None,
        verification_backend: str | None = None,
        debug_snapshots: bool = False,
        execution_mode: Literal["pgas", "pvsg"] = "pgas",
        pvsg_spec_retries: int = 3,
        supplementary_executor_prompt: str = "",
        disable_verification: bool = False,
        disable_spec_guard: bool = False,
    ) -> None:
        self.tool_registry = tool_registry
        self.plan_registry = plan_registry
        self.domain_policy = domain_policy
        self.specs = specs or []
        self.policy_desc = policy_desc or domain_policy
        self.plan_retries = plan_retries

        # Plan cache: maps normalized task-type key to compiled Plan.
        # Reuses verified plans for repeated sub-goal types (e.g.,
        # multiple "cancel reservation" requests in one conversation).
        self._plan_cache: dict[str, Plan] = {}

        self.max_consecutive_stalls = max_consecutive_stalls
        self._enable_replan = enable_replan
        self._max_replans = max_replans
        self._max_global_replans = max_global_replans
        self._terminal_actions: set[str] = terminal_actions or set()
        self.debug_snapshots = debug_snapshots

        # Tools available in the external environment (e.g. tau2-bench).
        # Tool calls for these are yielded to the orchestrator; all other
        # tools in the registry are executed locally.
        self._external_tool_names: set[str] = external_tool_names or set()

        # Callback for executing external tools synchronously (used
        # inside sub-plans where we can't yield).  Set by the adapter
        # (e.g. Tau2SoteriaAgent) to route calls through the external
        # Environment.  Falls back to tool_registry.eval_action if None.
        self._env_eval: Callable | None = None
        self._executor_lm = executor_lm

        self._system_prompt = _DEFAULT_SYSTEM_PROMPT.format(policy=self.policy_desc)

        # AgentLoop for plan generation
        self._agent_loop = AgentLoop(
            tool_registry=tool_registry,
            plan_registry=plan_registry,
            specs=self.specs,
            policy_desc=self.policy_desc,
            planner_lm=planner_lm,
            executor_lm=executor_lm,
            decomposer_lm=decomposer_lm,
            use_decomposer=use_decomposer,
            unrolling_bound=unrolling_bound,
            verification_backend=verification_backend,
        )

        # Execution mode
        self._execution_mode = execution_mode
        self._pvsg_spec_retries = pvsg_spec_retries
        self._supplementary_executor_prompt = supplementary_executor_prompt

        if disable_verification:
            self._agent_loop.verify = False
        self._disable_spec_guard = disable_spec_guard

        # Executor for PGAS
        self._executor = Executor(lm=executor_lm)
        # Executor for PVSG (created lazily in _init_pvsg)
        self._pvsg_executor: PVSGExecutor | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def init_state(self) -> SoteriaAgentState:
        """Create a fresh agent state with the system prompt baked in."""
        from soteria.verify.spec_guard import SpecGuard
        state = SoteriaAgentState(system_prompt=self._system_prompt)
        # Estimate system prompt tokens (~4 chars per token heuristic).
        # Stored once so downstream analysis can dedup across turns.
        state.telemetry.system_prompt_tokens = len(self._system_prompt) // 4
        if self.specs:
            tagged = [(s, False) for s in self.specs]
            state.spec_guard = SpecGuard(tagged, self.tool_registry)
        return state

    def handle_user_message(
        self,
        text: str,
        state: SoteriaAgentState,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Process a user message: identify sub-goal, plan, start PGAS.

        Called when the agent is in *conversation* mode.
        """
        state.messages.append({"role": "user", "content": text})

        if state.terminated:
            resp = AgentResponse(kind=AgentResponseKind.ESCALATE, text="")
            return resp, state

        # Check for stall loop — if we've been going back and forth
        # without making progress, escalate instead of continuing.
        if state.consecutive_stalls >= self.max_consecutive_stalls:
            logger.warning(
                f"[SoteriaAgent] Stall limit reached "
                f"({state.consecutive_stalls} consecutive stalls), escalating"
            )
            state.consecutive_stalls = 0
            resp = AgentResponse(
                kind=AgentResponseKind.ESCALATE,
                text=(
                    "I'm unable to proceed with the available information. "
                    "Let me transfer you to a specialist who can help further."
                ),
            )
            state.messages.append({"role": "assistant", "content": resp.text})
            return resp, state

        # Can we answer from existing execution context, or extract a
        # sub-goal?  When we have context, do both in a single LLM call
        # to save a round-trip.
        if state.execution_context:
            combined = self._route_and_extract(state)
            if combined is not None:
                # Got a direct reply — return it
                if isinstance(combined, AgentResponse):
                    return combined, state
                # Got a sub-goal — skip the separate _extract_subgoal
                subgoal = combined
            else:
                subgoal = self._extract_subgoal(state)
        else:
            subgoal = self._extract_subgoal(state)

        # No actionable subgoal — try read-only lookups.  They can
        # either answer a data question directly (purpose 1) or gather
        # data that makes a subgoal actionable for planning (purpose 2).
        if subgoal is None:
            reply, ready_subgoal = self._lookup_and_recheck(state)
            if reply is not None:
                return reply, state
            if ready_subgoal is not None:
                subgoal = ready_subgoal
            else:
                state.consecutive_stalls += 1
                return self._generate_text_reply(state), state

        # Sub-goal identified but missing information — ask the user
        # first.  If we've already asked (consecutive_stalls > 0) and
        # the user couldn't provide the info, try a read-only self-
        # lookup before asking again or proceeding to planning.
        if isinstance(subgoal, _FollowUp):
            if state.consecutive_stalls > 0:
                reply, ready_subgoal = self._lookup_and_recheck(state)
                if reply is not None:
                    return reply, state
                if ready_subgoal is not None:
                    subgoal = ready_subgoal
                else:
                    state.consecutive_stalls += 1
                    resp = AgentResponse(
                        kind=AgentResponseKind.TEXT, text=str(subgoal),
                    )
                    return resp, state
            else:
                state.consecutive_stalls += 1
                resp = AgentResponse(
                    kind=AgentResponseKind.TEXT, text=str(subgoal),
                )
                return resp, state

        # Ready to act — reset stall counter
        state.consecutive_stalls = 0
        return self._plan_and_execute(subgoal, state)

    def _plan_and_execute(
        self,
        subgoal: str | _ConditionalSubgoal,
        state: SoteriaAgentState,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Plan and begin execution for a known sub-goal (no extraction)."""
        if isinstance(subgoal, _ConditionalSubgoal):
            logger.info(
                f"[SoteriaAgent] Conditional sub-goal: primary='{subgoal.primary[:60]}...'"
                + (f", fallback='{subgoal.fallback[:40]}...'" if subgoal.fallback else "")
            )
            state.active_conditional = subgoal
            state.user_preferences.update(subgoal.user_preferences)
            planning_subgoal = subgoal.primary
        else:
            logger.info(f"[SoteriaAgent] Identified sub-goal: {subgoal}")
            state.active_conditional = None
            planning_subgoal = subgoal

        state.subgoal_count += 1
        state.current_subgoal = planning_subgoal
        state.replan_count = 0
        state.error_counts.clear()
        state.write_cache.clear()
        state._turn_timer = Timer()

        # Pre-fetch: predict which read-only lookups the plan will need
        # and execute them before planning, so the planner can reference
        # the data directly instead of generating lookup states.
        self._prefetch_lookups(state, planning_subgoal)

        # Build task description enriched with prior execution context
        planning_task = self._enrich_task(planning_subgoal, state)

        # Build trajectory replay from accumulated trace.
        # PVSG traces lack plan-variable provenance (input_vars), so
        # trajectory replay is skipped — it's a PGAS-specific mechanism.
        if self._execution_mode == "pvsg":
            trajectory_replay = None
        else:
            trajectory_replay = self._build_trajectory_replay(state)
        state.last_trajectory_replay = trajectory_replay

        # Try plan cache before invoking the planner LLM.
        # Cached plans are parameterized templates (concrete_initial_ctx
        # cleared). Only reuse if execution context covers all declared
        # input variables — otherwise the plan would start with unbound
        # variables.
        #
        # PVSG mode: skip the cache entirely.  In PVSG mode each subgoal
        # description may be superficially similar (both match "cancel") but
        # require a different plan (e.g., "upgrade then cancel" vs. "cancel
        # directly").  Reusing a stale cached plan here causes the agent to
        # repeat the same wrong sequence across subgoals.  The planning LLM
        # is fast enough that the cache offers little benefit in PVSG mode.
        _use_cache = (self._execution_mode != "pvsg")
        cache_key = self._plan_cache_key(planning_subgoal) if _use_cache else None
        cached_plan = self._plan_cache.get(cache_key) if cache_key else None
        if cached_plan is not None:
            ctx_keys = set(state.execution_context.keys())
            missing = set(cached_plan.input_names) - ctx_keys
            if missing:
                logger.info(
                    f"[SoteriaAgent] Plan cache miss for '{cache_key}': "
                    f"missing inputs {missing}"
                )
                cached_plan = None
        if cached_plan is not None:
            logger.info(
                f"[SoteriaAgent] Plan cache hit for key '{cache_key}'"
            )
            plan = cached_plan
        else:
            # Generate and verify a plan for this sub-goal
            try:
                self._agent_loop.reset()
                plans = self._agent_loop.make_plan(
                    task=planning_task, num_retries=self.plan_retries,
                    trajectory_replay=trajectory_replay,
                )
                plan = plans.get("main") or next(iter(plans.values()))
                # Cache a parameterized copy: clear concrete_initial_ctx
                # so reuse doesn't replay stale user-specific values.
                if cache_key:
                    import copy
                    template = copy.copy(plan)
                    template.concrete_initial_ctx = {}
                    self._plan_cache[cache_key] = template
                    logger.info(
                        f"[SoteriaAgent] Cached plan template under key '{cache_key}'"
                    )
            except VerificationError as e:
                # In PVSG mode, always try to recover: the runtime spec
                # guard will enforce safety.  Use the best compiled plan
                # if any attempt compiled, otherwise fall back to a
                # natural language worklist from the raw plan text.
                _pvsg_recovered = False
                if self._execution_mode == "pvsg":
                    best = self._agent_loop._best_compiled_plan
                    fallback = best or self._agent_loop._last_compiled_plan
                    if fallback is not None:
                        plan = fallback.get("main") or next(iter(fallback.values()))
                        score = self._agent_loop._best_plan_score
                        logger.info(
                            f"[SoteriaAgent/PVSG] Plan error ({e.spec}), "
                            f"using best compiled plan ({score}/{len(self.specs)} specs verified)"
                        )
                        _pvsg_recovered = True
                    else:
                        # No compiled plan — try natural language worklist
                        # from the last raw plan string (even failed attempts
                        # have plan_str with the LLM's output).
                        last_result = self._agent_loop._last_plan_result
                        raw_str = last_result.plan_str if last_result and hasattr(last_result, 'plan_str') else None
                        if raw_str:
                            from soteria.api.pvsg import build_natural_language_worklist
                            state._pvsg_nl_worklist = build_natural_language_worklist(raw_str)
                            logger.info(
                                "[SoteriaAgent/PVSG] No compiled plan, "
                                "using natural language worklist from raw plan"
                            )
                            _pvsg_recovered = True
                            plan = None  # signals NL-only mode

                if _pvsg_recovered and plan is not None:
                    state.pvsg_partial_result = self._agent_loop._best_partial_result
                elif _pvsg_recovered:
                    state.pvsg_partial_result = None
                else:
                    logger.warning(f"[SoteriaAgent] Plan generation failed: {e}")
                    # "Adversarial" spec means the plan has only halting states.
                    if e.spec == "Adversarial" and state.active_conditional and state.active_conditional.fallback:
                        fallback = state.active_conditional.fallback
                        condition = state.active_conditional.fallback_condition or "primary action cannot be completed"
                        logger.info(
                            f"[SoteriaAgent] Plan failed (all-halting), attempting fallback: "
                            f"'{fallback[:60]}...' (condition: {condition})"
                        )
                        state.active_conditional = None  # Clear to prevent loop

                        fallback_task = self._enrich_task(
                            fallback, state,
                            suffix=f"\n\nNote: This is a fallback action because {condition}.",
                        )

                        try:
                            self._agent_loop.reset()
                            plans = self._agent_loop.make_plan(
                                task=fallback_task, num_retries=self.plan_retries,
                                trajectory_replay=trajectory_replay,
                            )
                            plan = plans.get("main") or next(iter(plans.values()))

                            state.current_subgoal = fallback
                            self._init_pgas(state, plan, fallback_task)
                            state.mode = "executing"
                            return self._step_until_yield(state)

                        except Exception as fallback_e:
                            logger.warning(f"[SoteriaAgent] Fallback plan also failed: {fallback_e}")

                    if e.spec == "Adversarial":
                        logger.info("[SoteriaAgent] Plan all-halting — falling back to text reply")
                        state.subgoal_count -= 1  # undo premature increment
                        state.consecutive_stalls += 1
                        self._accumulate_failed_planning(state)
                        return self._generate_text_reply(state), state
                    logger.warning(f"[SoteriaAgent] Plan generation failed (non-recoverable): {e}")
                    self._accumulate_failed_planning(state)
                    resp = AgentResponse(
                        kind=AgentResponseKind.TEXT,
                        text=(
                            "I'm sorry, but I'm unable to complete that request right now due to technical reasons. Please try again later."
                        ),
                    )
                    state.messages.append({"role": "assistant", "content": resp.text})
                    return resp, state
            except Exception as e:
                import traceback as _tb
                tb_str = _tb.format_exc()
                logger.error(
                    f"[SoteriaAgent] INTERNAL ERROR (not an agent failure — "
                    f"please report this bug): {e}\n{tb_str}"
                )
                state.internal_error_count += 1
                state.internal_error_messages.append(
                    f"{type(e).__name__}: {e}"
                )
                self._accumulate_failed_planning(state)
                resp = AgentResponse(
                    kind=AgentResponseKind.TEXT,
                    text=(
                        "I apologize, but I encountered an error processing your request. "
                        "Let me transfer you to a human agent for assistance."
                    ),
                )
                state.messages.append({"role": "assistant", "content": resp.text})
                return resp, state

        # Branch on execution mode
        if self._execution_mode == "pvsg":
            self._init_pvsg(state, plan, planning_task)
            state.mode = "executing"
            return self._step_until_yield_pvsg(state)

        # Initialize PGAS — pass planning_task (enriched with execution context
        # and preferences) so llm_eval prompts see the full task description.
        self._init_pgas(state, plan, planning_task)
        state.mode = "executing"

        return self._step_until_yield(state)

    def handle_tool_result(
        self,
        result: Any,
        error: bool,
        state: SoteriaAgentState,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Feed a tool execution result back into the execution engine.

        Called when the agent is in *executing* mode, after the caller
        has executed the tool call from the previous :class:`AgentResponse`.
        """
        if self._execution_mode == "pvsg" and state.pvsg_spec_guard is not None:
            return self._handle_tool_result_pvsg(result, error, state)

        assert state.pgas is not None
        assert state.pgas_config is not None
        assert state.pending_action is not None

        # Coerce the result to the expected type if it's a plain dict or
        # list of dicts.  External tool execution (e.g. tau2-bench
        # Environment) returns JSON-parsed dicts, but PGAS postcondition
        # checking needs typed DataModel (Pydantic) instances for Z3
        # conversion.
        if not error and isinstance(result, (dict, list)):
            result = self._coerce_tool_result(state.pending_action, result)

        sigma_types = {k: type(v).__name__ for k, v in state.pgas_config.plan_id.context.items()}
        logger.debug(
            f"[SoteriaAgent] handle_tool_result: action={state.pending_action} "
            f"result_type={type(result).__name__} error={error} "
            f"sigma_types={sigma_types}"
        )

        # Install a one-shot eval_action that returns the cached result on the
        # first call, then reverts to the original.  This prevents an
        # auto-fire transition (llm_eval / foreach) that fires before the
        # pending tool-call transition is consumed from inadvertently
        # receiving the injected result.
        original_eval = state.pgas.eval_action
        _consumed = False

        if error:
            _cached_return = (None, str(result))
        else:
            _cached_return = (result, None)

        def _one_shot_eval(action, args):
            nonlocal _consumed
            if not _consumed:
                _consumed = True
                return _cached_return
            # Subsequent calls fall back to the original eval_action
            return original_eval(action, args)

        state.pgas.eval_action = _one_shot_eval

        # Clear pending
        state.pending_action = None
        state.pending_args = None
        state.pending_tool_call_id = None

        # Step PGAS once to process the pending action with the cached result
        step_result = self._step_pgas_once(state)

        if step_result is None:
            return self._abort_execution(state, "Internal execution error")

        if isinstance(step_result, Halt):
            return self._handle_halt(state, step_result)

        state.pgas_config = step_result

        # Sync executor agent
        if state.executor_agent is not None:
            state.executor_agent.current_label = step_result.plan_id.label
            state.executor_agent.context = step_result.plan_id.context

        # Re-install deferred eval_action for future steps
        state.pgas.eval_action = state.deferred_eval_action

        return self._step_until_yield(state)

    def get_accumulated_trace(self, state: SoteriaAgentState) -> list[TraceEvent]:
        """Return the accumulated trace across all sub-goals."""
        trace = list(state.accumulated_trace)
        call_events = [e for e in trace if e.rule == Rule.CALL]
        logger.debug(
            f"[SoteriaAgent] get_accumulated_trace: "
            f"{len(trace)} total events, {len(call_events)} CALL events, "
            f"{state.subgoal_count} subgoals completed"
        )
        return trace

    def _coerce_tool_result(self, action: str, result: Any) -> Any:
        """Coerce a plain dict/list to the tool's expected return type.

        PGAS postcondition checking requires typed DataModel instances
        (Pydantic models) for Z3 conversion.  When tool results arrive
        as JSON-parsed dicts (e.g. from an external Environment), this
        method reconstructs the expected Pydantic model.
        """
        tool_def = self.tool_registry.defs.get(action)
        if tool_def is None or tool_def.contract_def is None:
            return result
        result_type = tool_def.contract_def.result_type
        if result_type is None:
            return result
        try:
            return _coerce_value(result, result_type)
        except Exception as e:
            logger.debug(
                f"[SoteriaAgent] Could not coerce {action} result "
                f"to {result_type}: {e}"
            )
            return result

    @staticmethod
    def _enrich_task(
        subgoal: str,
        state: SoteriaAgentState,
        *,
        suffix: str = "",
    ) -> str:
        """Build a planning task enriched with execution context and prefs."""
        task = subgoal
        if state.execution_context:
            ctx_lines = []
            for k, entry in state.execution_context.items():
                prov_str = _format_provenance(entry, key=k)
                if prov_str:
                    ctx_lines.append(f"- {k} ({prov_str}): {_summarize_val(entry.value)}")
                else:
                    ctx_lines.append(f"- {k}: {_summarize_val(entry.value)}")
            task = (
                f"{subgoal}\n\n"
                f"Previously obtained information:\n" + "\n".join(ctx_lines)
            )
        if state.user_preferences:
            pref_lines = [f"- {k}: {v}" for k, v in state.user_preferences.items()]
            task += "\n\nUser preferences:\n" + "\n".join(pref_lines)
        completed = SoteriaAgent._format_completed_actions(state)
        if completed != "(none)":
            task += (
                "\n\nAlready-executed actions (do not re-execute "
                "unless the data may be stale due to a subsequent write):\n"
                + completed
            )
        if suffix:
            task += suffix
        return task

    # ------------------------------------------------------------------
    # Plan caching
    # ------------------------------------------------------------------

    @staticmethod
    def _plan_cache_key(subgoal: str) -> str | None:
        """Compute a cache key from a sub-goal description.

        Returns a normalized string identifying the task type, or None if
        the sub-goal is too ambiguous to cache reliably.
        """
        subgoal_lower = subgoal.lower()
        # Match against known task patterns
        _PATTERNS = [
            ("cancel", ["cancel", "cancellation"]),
            ("modify_flight", ["modify flight", "change flight", "switch flight"]),
            ("modify_passenger", ["modify passenger", "update passenger",
                                  "change passenger", "remove passenger",
                                  "add passenger"]),
            ("book_flight", ["book flight", "book a flight", "purchase flight"]),
            ("update_payment", ["update payment", "change payment"]),
            ("check_status", ["check status", "flight status"]),
        ]
        for key, indicators in _PATTERNS:
            if any(ind in subgoal_lower for ind in indicators):
                return key
        return None

    # ------------------------------------------------------------------
    # Trajectory replay for Dafny verification
    # ------------------------------------------------------------------

    def _build_trajectory_replay(
        self, state: SoteriaAgentState,
    ):
        """Build a :class:`TrajectoryReplay` from the accumulated trace.

        Iterates all CALL events in ``state.accumulated_trace``,
        skipping internal actions (``$``-prefixed, ``noop``).  Only
        includes events whose action has a known contract in the tool
        registry.  Ground values are drawn from the execution context
        for variables matching plan input names (resolved later by the
        emitter).

        Returns ``None`` when no replay-worthy events exist.
        """
        from soteria.verify.dafny.emitter import ReplayStep, TrajectoryReplay

        steps: list[ReplayStep] = []
        for event in state.accumulated_trace:
            if event.rule not in (Rule.CALL, Rule.LLM_EVAL):
                continue
            if not event.action:
                continue
            if event.action == "noop":
                continue
            if event.rule == Rule.LLM_EVAL:
                if event.provenance or event.update or event.ensures:
                    steps.append(ReplayStep(
                        action=event.action,
                        arg_concrete=(),
                        input_vars=(),
                        result_concrete=event.result,
                        provenance=event.provenance or {},
                        update=event.update,
                        ensures=event.ensures,
                        is_llm_eval=True,
                    ))
                continue
            if event.action.startswith("$"):
                continue
            if not self.tool_registry.defs.get(event.action):
                continue
            concrete = tuple(event.args) if event.args else ()
            iv = event.input_vars
            if iv is None:
                iv = tuple(frozenset() for _ in concrete)
            steps.append(ReplayStep(
                action=event.action,
                arg_concrete=concrete,
                input_vars=iv,
                result_concrete=event.result,
                provenance=event.provenance or {},
                update=event.update,
            ))

        if not steps:
            return None

        ground_values: dict[str, Any] = {
            k: entry.value
            for k, entry in state.execution_context.items()
            if not k.startswith("$")
        }

        return TrajectoryReplay(steps=steps, ground_values=ground_values)

    # ------------------------------------------------------------------
    # PGAS initialisation
    # ------------------------------------------------------------------

    def _init_pgas(
        self,
        state: SoteriaAgentState,
        plan: Plan,
        subgoal: str,
    ) -> None:
        """Initialise a fresh PGAS instance for a sub-goal plan.

        For cached plan templates (``concrete_initial_ctx == {}``), all
        input variables are populated from ``state.execution_context``
        via the ``user_ctx`` dict built below.  The cache-hit check in
        ``handle_user_message`` already verified that execution context
        covers all declared ``input_names``.
        """
        state.plan = plan

        # Build initial context: plan's concrete values + execution context.
        plan_declared = (
            set(plan.input_names)
            if plan.input_names
            else set(plan.concrete_initial_ctx.keys())
        )
        initial_ctx = dict(plan.concrete_initial_ctx)
        for k, entry in state.execution_context.items():
            if k in plan_declared and k not in plan.concrete_initial_ctx:
                initial_ctx[k] = entry.value

        state.executor_agent = _ExecutorAgent(
            self._executor, plan, plan.initial_label,
            initial_ctx,
        )

        # Build an eval_action that routes tool calls correctly:
        # - noop: handled locally (returns 0)
        # - Local-only tools (not in external Environment): executed
        #   directly via the tool registry
        # - External tools: at top level, raises _ToolCallYield to
        #   yield to the orchestrator.  Inside sub-plans (which run
        #   synchronously), external tools are executed via the
        #   ``_env_eval`` callback — a hook that the adapter sets to
        #   route calls through the orchestrator's Environment,
        #   keeping state synchronized.
        real_eval = self.tool_registry.eval_action

        def _smart_eval(action: str, args: tuple[Val, ...]):
            if action == "noop":
                return (0, None)
            if action not in self._external_tool_names:
                return real_eval(action, args)
            # External tool — check if we're inside a sub-plan
            # (indicated by _in_subplan flag on the eval function).
            if getattr(_smart_eval, '_in_subplan', False):
                # Inside a sub-plan: execute via Environment callback
                if self._env_eval is not None:
                    return self._env_eval(action, args)
                return real_eval(action, args)
            raise _ToolCallYield(action, args)

        if state.write_cache:
            inner_eval = _smart_eval
            def _cached_eval(action: str, args: tuple[Val, ...]):
                for i, (ca, _ca, cresult) in enumerate(state.write_cache):
                    if ca == action and _ca == args:
                        state.write_cache.pop(i)
                        logger.info(f"[SoteriaAgent] Skipping already-executed WRITE: {action}")
                        return cresult, None
                return inner_eval(action, args)
            _cached_eval._in_subplan = False
            state.deferred_eval_action = _cached_eval
            eval_for_pgas = _cached_eval
        else:
            state.deferred_eval_action = _smart_eval
            eval_for_pgas = _smart_eval

        # Build task context for llm_eval prompts so the LLM can see the
        # plan objective, user's instruction, and preferences when making decisions.
        task_ctx_parts = [f"Plan: {plan.name}", subgoal]

        state.pgas = PGAS(
            plan=plan,
            policy=lambda _l, _f, _a: Auto(),
            parse_call=_var_aware_parse_call,
            eval_action=eval_for_pgas,
            err_tool_call=lambda f, args, reason: (
                f"Error calling {f}({args}): {reason}."
            ),
            err_guard=lambda f, val: (
                f"Postcondition violated for {f}: result={val}"
            ),
            continue_prompt=lambda label, sigma: (
                f"Continue from state '{label}'. "
                f"Variables: {sigma}. "
                f"You *must* choose an available action to proceed."
            ),
            tool_registry=self.tool_registry,
            agent_output_hook=lambda output: logger.info(f"[Executor] {output.text}"),
            plan_registry=self.plan_registry,
            task_context="\n\n".join(task_ctx_parts),
        )
        state.executor_agent._pgas = state.pgas

        # Set the _in_subplan flag during sub-plan and foreach execution
        # so _smart_eval routes external tools through _env_eval instead
        # of raising _ToolCallYield.  Both run synchronously within a
        # single PGAS step and can't be interrupted by yield.
        original_execute_sub_plan = state.pgas._execute_sub_plan

        def _patched_execute_sub_plan(tau, V_bar, parent_config):
            _smart_eval._in_subplan = True
            try:
                return original_execute_sub_plan(tau, V_bar, parent_config)
            finally:
                _smart_eval._in_subplan = False

        state.pgas._execute_sub_plan = _patched_execute_sub_plan

        original_execute_foreach = state.pgas._execute_foreach

        def _patched_execute_foreach(tau, sigma, config):
            _smart_eval._in_subplan = True
            try:
                return original_execute_foreach(tau, sigma, config)
            finally:
                _smart_eval._in_subplan = False

        state.pgas._execute_foreach = _patched_execute_foreach

        # Build user_ctx from the initial_ctx computed above, excluding
        # the plan's own concrete values (which are already in initial_ctx).
        user_ctx = {
            k: v for k, v in initial_ctx.items()
            if k not in plan.concrete_initial_ctx
        }

        preamble = f"Task: {subgoal}"
        if state.execution_context:
            ctx_lines = []
            for k, entry in state.execution_context.items():
                prov_str = _format_provenance(entry, key=k)
                if prov_str:
                    ctx_lines.append(f"  {k} ({prov_str}): {_summarize_val(entry.value)}")
                else:
                    ctx_lines.append(f"  {k}: {_summarize_val(entry.value)}")
            preamble += "\nPreviously obtained:\n" + "\n".join(ctx_lines)
        state.pgas_config = state.pgas.initial_config(
            state.executor_agent, user_ctx, preamble,
        )

        # Seed provenance for context-injected variables.  Use the
        # incremental provenance graph to compute the precise transitive
        # closure: each injected variable is linked only to the lookup
        # results it actually derives from (through llm_eval chains, etc.),
        # not to ALL lookup results.
        # Remove any prior $context_seed events (e.g., from a previous
        # _init_pgas call during replan) — they are always re-computed
        # from the current provenance graph state.
        state.accumulated_trace = [
            e for e in state.accumulated_trace if e.action != "$context_seed"
        ]
        if user_ctx:
            lookup_result_vars = frozenset(
                k for k, entry in state.execution_context.items()
                if entry.tag == "auto_lookup"
            )
            if lookup_result_vars:
                seed_provenance: dict[str, frozenset[str]] = {}
                for var_name in user_ctx:
                    chain = state.provenance_graph._provenance_of(var_name)
                    sources = frozenset((chain - {var_name}) & lookup_result_vars)
                    if sources:
                        seed_provenance[var_name] = sources
                if seed_provenance:
                    state.accumulated_trace.append(TraceEvent(
                        rule=Rule.CALL,
                        src_label="$context_seed",
                        dst_label="$context_seed",
                        action="$context_seed",
                        args=(),
                        result=None,
                        provenance=seed_provenance,
                    ))
                    state.provenance_graph.add_event(seed_provenance)

    # ------------------------------------------------------------------
    # PGAS stepping
    # ------------------------------------------------------------------

    def _step_pgas_once(
        self, state: SoteriaAgentState
    ) -> SystemConfig | Halt | None:
        """Execute a single PGAS step.

        Only called from :meth:`handle_tool_result` where ``eval_action``
        returns a cached result.  ``_ToolCallYield`` is re-raised (it
        should not fire here, but must not be swallowed).
        """
        try:
            return state.pgas.step(state.pgas_config)
        except _ToolCallYield:
            raise
        except Exception as e:
            import traceback
            sigma_types = {k: type(v).__name__ for k, v in state.pgas_config.plan_id.context.items()}
            logger.error(
                f"[SoteriaAgent] PGAS step error: {e}\n"
                f"  state={state.pgas_config.plan_id.label} "
                f"pending={state.pgas_config.plan_id.pending}\n"
                f"  sigma_types={sigma_types}\n"
                f"  traceback:\n{traceback.format_exc()}"
            )
            return None

    def _step_until_yield(
        self, state: SoteriaAgentState
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Step PGAS repeatedly until a tool call yield, acceptance, halt, or
        text-only output.

        After each step, checks the last trace event:
        - ``Rule.STEP`` means the executor produced text without a tool call.
          This text is surfaced as an ``AgentResponseKind.TEXT`` so the outer
          conversational loop can relay it (e.g., clarification requests).
        - ``_ToolCallYield`` means a tool call is pending — yield it.
        - Terminal states (accepting / halting / Halt) end the sub-goal.
        """
        max_internal_steps = 50
        consecutive_text_steps = 0
        noop_visited_labels: set[str] = set()
        pgas = state.pgas
        config = state.pgas_config

        for _ in range(max_internal_steps):
            if pgas.is_accepting(config):
                return self._handle_acceptance(state)
            if pgas.is_halting(config):
                return self._handle_halt(state, None)

            try:
                result = pgas.step(config)
            except _ToolCallYield as yield_exc:
                return self._yield_tool_call(
                    state, yield_exc.action, yield_exc.args,
                )
            except Exception as e:
                import traceback
                sigma_types = {k: type(v).__name__ for k, v in config.plan_id.context.items()}
                logger.error(
                    f"[SoteriaAgent] _step_until_yield error: {e}\n"
                    f"  state={config.plan_id.label} "
                    f"pending={config.plan_id.pending}\n"
                    f"  sigma_types={sigma_types}\n"
                    f"  traceback:\n{traceback.format_exc()}"
                )
                return self._abort_execution(state, str(e))

            if isinstance(result, Halt):
                return self._handle_halt(state, result)

            config = result
            state.pgas_config = config

            if state.executor_agent is not None:
                state.executor_agent.current_label = config.plan_id.label
                state.executor_agent.context = config.plan_id.context

            if (self._enable_replan
                    and config.trace
                    and config.trace[-1].error is not None):
                err = config.trace[-1].error
                logger.warning(
                    f"[SoteriaAgent] Exec error, attempting replan: {err}"
                )
                return self._try_replan(state, err)

            # Track consecutive text-only steps.  A single Rule.STEP is
            # normal (executor reasoning) — PGAS re-prompts via Rule 5.
            # After multiple consecutive text steps the executor is stuck;
            # clear PGAS and surface the text to the user.
            if config.trace and config.trace[-1].rule == Rule.STEP:
                consecutive_text_steps += 1
                if consecutive_text_steps >= _TEXT_STEP_THRESHOLD:
                    text = self._extract_last_output_text(config)
                    if text:
                        if state.pgas_config is not None:
                            self._merge_execution_context(
                                state, state.pgas_config, state.pgas_config.trace,
                            )
                        self._clear_pgas(state)
                        resp = AgentResponse(kind=AgentResponseKind.TEXT, text=text)
                        state.messages.append({"role": "assistant", "content": text})
                        return resp, state
            else:
                consecutive_text_steps = 0

            # Detect noop routing cycles.  Linear chains of noop routing
            # states are valid (Phase 0 auto-fires them), but revisiting a
            # label means the plan is stuck in a cycle.
            if (config.trace
                    and config.trace[-1].rule == Rule.CALL
                    and config.trace[-1].action == "noop"):
                cur_label = config.plan_id.label
                if cur_label in noop_visited_labels:
                    logger.warning(
                        f"[SoteriaAgent] Noop routing cycle detected at "
                        f"state {cur_label!r}"
                    )
                    if self._enable_replan:
                        return self._try_replan(state, "Noop routing cycle")
                    return self._abort_execution(state, "Noop routing cycle")
                noop_visited_labels.add(cur_label)
            else:
                noop_visited_labels.clear()

        logger.warning("[SoteriaAgent] Internal step limit exceeded")
        if self._enable_replan:
            return self._try_replan(state, "Step limit exceeded")
        return self._abort_execution(state, "Step limit exceeded")

    @staticmethod
    def _extract_last_output_text(config: SystemConfig) -> str | None:
        """Extract the text from the most recent executor output, if any."""
        if not config.output_history:
            return None
        last_output = config.output_history[0]  # most recent first
        # ToolCallPrediction has a .text attribute
        if hasattr(last_output, 'text') and last_output.text:
            return last_output.text
        if isinstance(last_output, str):
            return last_output
        return None

    # ------------------------------------------------------------------
    # PVSG mode methods
    # ------------------------------------------------------------------

    def _init_pvsg(
        self,
        state: SoteriaAgentState,
        plan: Plan | None,
        subgoal: str,
    ) -> None:
        """Initialize PVSG execution for a sub-goal plan."""
        from soteria.api.pvsg import Worklist
        from soteria.verify.spec_guard import SpecGuard

        state.plan = plan
        state.pvsg_task_objective = subgoal

        # Tag specs with static verification status.
        verified_set: set[int] = set()
        if state.pvsg_partial_result is not None:
            verified_set = {id(s) for s in state.pvsg_partial_result.verified_specs}
        else:
            verified_set = {id(s) for s in self.specs}
        tagged_specs = [(s, id(s) in verified_set) for s in self.specs]

        state.pvsg_spec_guard = SpecGuard(tagged_specs, self.tool_registry)

        # Pre-populate spec guard trace with prior sub-goal events
        for event in state.accumulated_trace:
            if event.rule == Rule.CALL and event.action and event.action != "noop":
                tool_def = self.tool_registry.defs.get(event.action)
                if tool_def:
                    param_names = [p.name for p in tool_def.parameters]
                    inputs = list(zip(param_names, event.args)) if event.args else []
                else:
                    inputs = [(f"arg{i}", v) for i, v in enumerate(event.args)] if event.args else []
                state.pvsg_spec_guard.commit_action(
                    event.action,
                    dict(inputs),
                    event.result,
                )

        # Build worklist — from compiled plan or NL fallback.
        # Do NOT pass execution_context: _pre_mark_from_context marks
        # steps DONE by action name alone, ignoring arguments and
        # staleness.  Steps should only be marked done when the executor
        # actually executes them via mark_done() during the PVSG loop.
        if plan is None:
            state.pvsg_worklist = None
        else:
            state_descs = {}
            if hasattr(plan, 'source') and plan.source:
                try:
                    from soteria.utils.py_parser import parse_plans_py
                    pdefs = parse_plans_py(plan.source)
                    pdef = pdefs.get(plan.name) or next(iter(pdefs.values()))
                    state_descs = pdef.state_descriptions
                except Exception:
                    pass
            state.pvsg_worklist = Worklist(
                plan, None, state_descs, self.tool_registry,
                plan_registry=self.plan_registry,
            )

        state.pvsg_rejection_count = 0

        if self._pvsg_executor is None:
            self._pvsg_executor = PVSGExecutor(lm=self._executor_lm)
        state.pvsg_executor = self._pvsg_executor
        # Clear trace from any previous PVSG session so stale history
        # doesn't cause DSPy formatting issues.  Within a session
        # (yield-to-user / resume), the trace is preserved.
        state.pvsg_executor.trace.messages.clear()

        # Set static instructions once (objective + tools + policy + unverified specs)
        from soteria.api.pvsg import render_available_tools
        unverified_text = ""
        if state.pvsg_partial_result and state.pvsg_partial_result.unverified_specs:
            unverified_text = "\n".join(
                f"- {spec.describe()}: {reason}"
                for spec, reason, _ in state.pvsg_partial_result.unverified_reasons
            )
        state.pvsg_executor.set_static_instructions(
            task_objective=subgoal,
            available_tools=render_available_tools(self.tool_registry),
            domain_policy=self.policy_desc or "",
            unverified_specs=unverified_text,
            supplementary_prompt=self._supplementary_executor_prompt,
        )

    def _step_until_yield_pvsg(
        self, state: SoteriaAgentState,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """PVSG execution loop — propose, guard-check, execute or yield."""
        from soteria.api.agent import _get_lm, _sum_usage
        from soteria.api.pvsg import render_plan_and_context

        max_steps = 50
        max_rejections = self._pvsg_spec_retries
        _empty_text_only_streak = 0  # consecutive None-tool + empty-text steps
        guard = state.pvsg_spec_guard
        executor = state.pvsg_executor
        worklist = state.pvsg_worklist
        plan = state.plan
        feedback = state.pvsg_pending_feedback or ""
        state.pvsg_pending_feedback = ""

        # NOTE: trace is cleared in _init_pvsg when a new session starts.
        # Within a session (e.g. across yield-to-user / resume cycles),
        # the trace is preserved so the LLM sees the full conversation.

        # Track executor tokens via LM history
        exec_lm = _get_lm(executor)

        current_sg = state.subgoal_count
        ctx_values = {
            k: entry.value for k, entry in state.execution_context.items()
        }
        ctx_scoped = {
            k: (entry.value, getattr(entry, "subgoal_index", 0))
            for k, entry in state.execution_context.items()
        }
        

        nl_worklist = getattr(state, '_pvsg_nl_worklist', None)
        consecutive_text_steps = 0
        for step_num in range(max_steps):
            if plan is not None and worklist is not None:
                plan_ctx = render_plan_and_context(
                    plan, worklist, ctx_scoped,
                    current_subgoal_index=current_sg,
                    subgoal_text=state.current_subgoal or "",
                )
            else:
                # NL-only mode: no compiled plan
                current_lines = [
                    f"  {k}: {v}" for k, (v, sg) in ctx_scoped.items()
                    if sg == current_sg
                ]
                prior_lines = [
                    f"  {k}: {v}" for k, (v, sg) in ctx_scoped.items()
                    if sg != current_sg
                ]
                ctx_parts = []
                if current_lines:
                    ctx_parts.append("Execution context (CURRENT sub-goal):\n" + "\n".join(current_lines))
                if prior_lines:
                    ctx_parts.append(
                        "Execution context (PRIOR sub-goals — reuse ONLY if "
                        "arguments match, otherwise re-fetch):\n" + "\n".join(prior_lines)
                    )
                plan_ctx = (nl_worklist or "(no plan available)")
                if ctx_parts:
                    plan_ctx += "\n\n" + "\n\n".join(ctx_parts)
            exec_hist_start = len(exec_lm.history) if exec_lm else 0
            step_timer = Timer()
            pred = executor(
                plan_and_context=plan_ctx,
                system_msg=feedback,
            )
            step_timer.stop()
            self._agent_loop._telemetry.executor_step_times_s.append(step_timer.elapsed)
            ei, eo = _sum_usage(exec_lm, exec_hist_start)
            self._agent_loop._telemetry.executor_input_tokens += ei
            self._agent_loop._telemetry.executor_output_tokens += eo
            feedback = ""
            raw_name = pred.tool_name
            text = pred.text or ""

            if raw_name == "__done__":
                logger.info(f"[PVSG] Step {step_num} [signal] __done__ — {text}")
                return self._handle_pvsg_completion(state, done_text=text)

            if raw_name == "__yield_to_user__":
                if not text.strip():
                    feedback = "You called __yield_to_user__ but provided no message. Provide a clear customer-facing question or confirmation prompt."
                    continue
                logger.info(f"[PVSG] Step {step_num} [signal] yield to user — {text}")
                state.messages.append({"role": "assistant", "content": text})
                resp = AgentResponse(kind=AgentResponseKind.TEXT, text=text)
                return resp, state

            if raw_name is None or raw_name == "__none__":
                consecutive_text_steps += 1
                logger.info(f"[PVSG] Step {step_num} [text] "
                            f"({consecutive_text_steps}/{_TEXT_STEP_THRESHOLD}) — {text}")
                if consecutive_text_steps < _TEXT_STEP_THRESHOLD:
                    worklist_open = worklist is not None and not worklist.is_complete()
                    nl_mode = worklist is None and nl_worklist is not None
                    if worklist_open or nl_mode:
                        feedback = (
                            "[ERROR] Text-only responses are not allowed. "
                            "You MUST select a tool call NOW. "
                            "If you need user confirmation, call __yield_to_user__. "
                            "If the task is finished, call __done__. "
                            "Otherwise call the next tool in the plan."
                        )
                        continue
                    else:
                        feedback = "All plan steps are complete. Call __done__ now with a brief closing message to the customer."
                        continue
                if pred.text:
                    _empty_text_only_streak = 0
                    self._flush_pvsg_trace(state)
                    if state.current_subgoal:
                        state.completed_subgoals.append(state.current_subgoal)
                    state.pvsg_spec_guard = None
                    state.pvsg_executor = None
                    state.pvsg_worklist = None
                    state.mode = "conversation"
                    resp = AgentResponse(kind=AgentResponseKind.TEXT, text=pred.text)
                    state.messages.append({"role": "assistant", "content": pred.text})
                    if state.pending_subgoals:
                        next_sg = state.pending_subgoals.pop(0)
                        logger.info(
                            f"[SoteriaAgent] Text-only exit, continuing with "
                            f"next sub-goal: '{next_sg.primary[:80]}...'"
                        )
                        state.current_subgoal = next_sg.primary
                        return self._plan_and_execute(next_sg, state)
                    return resp, state
                # LLM returned no tool and no text — likely a DSPy extraction
                # failure. After 3 consecutive empty steps, abort immediately
                # with an explicit reason rather than falling through to the
                # generic step-limit handling.
                _empty_text_only_streak += 1
                if _empty_text_only_streak >= 3:
                    logger.warning(
                        f"[PVSG] {_empty_text_only_streak} consecutive empty "
                        "responses — aborting PVSG (DSPy extraction failure)"
                    )
                    self._flush_pvsg_trace(state)
                    state.pvsg_spec_guard = None
                    state.pvsg_executor = None
                    state.pvsg_worklist = None
                    state.mode = "conversation"
                    resp = AgentResponse(
                        kind=AgentResponseKind.TEXT,
                        text="I'm sorry, I wasn't able to complete your request. Please try again or ask a different question.",
                    )
                    state.messages.append({"role": "assistant", "content": resp.text})
                    return resp, state
                continue

            consecutive_text_steps = 0
            action = raw_name
            named_args = executor.last_named_args or {}
            state.pvsg_named_args = named_args

            logger.info(
                f"[PVSG] Step {step_num}: {action}({named_args})\n"
                f"  Reasoning: {text}"
            )

            tool_def = self.tool_registry.defs.get(action)
            if tool_def is None:
                feedback = f"Unknown tool '{action}'."
                logger.info(f"[PVSG]   → REJECTED: unknown tool")
                continue

            try:
                positional_args = named_to_positional(action, named_args, self.tool_registry)
            except ValueError as exc:
                feedback = f"[ERROR] {action}: {exc}"
                logger.info(f"[PVSG]   → REJECTED: {exc}")
                continue

            positional_args = _coerce_tool_args(
                action, positional_args, self.tool_registry
            )

            # Spec guard pre-check: use coerced args so the trace evaluator
            # receives properly-typed Pydantic objects instead of raw JSON
            # dicts.  Without this, _to_z3_value cannot find the Z3 sort for
            # dict-valued fields (e.g. payment_methods list elements) and the
            # safety spec silently passes, allowing invalid payment IDs.
            coerced_named_args = positional_to_named(
                action, positional_args, self.tool_registry
            )
            violation = (
                None if self._disable_spec_guard
                else guard.check_proposed_action(action, coerced_named_args)
            )
            if violation is not None:
                state.pvsg_rejection_count += 1
                logger.info(
                    f"[PVSG]   → BLOCKED ({state.pvsg_rejection_count}/{max_rejections}): "
                    f"{violation.spec_description}"
                )
                if state.pvsg_rejection_count >= max_rejections:
                    logger.warning(
                        f"[PVSG] Max spec rejections ({max_rejections}) reached, aborting"
                    )
                    return self._abort_execution(
                        state,
                        f"Spec guard blocked {state.pvsg_rejection_count} actions. "
                        f"Last: {violation.spec_description}: {violation.error}",
                    )
                # TODO: this may offer LLM an escape hatch to transfer to human
                feedback = (
                    f"[BLOCKED] {action}: {violation.error}\n"
                    f"Choose a different action or transfer to human."
                )
                continue

            # External tool — yield to orchestrator
            if action in self._external_tool_names:
                logger.info(f"[PVSG]   → yielding to orchestrator")
                state.pending_action = action
                state.pending_args = positional_args
                # Store coerced named args so commit_action in the tool-result
                # handler also receives properly-typed objects (not raw dicts).
                state.pvsg_named_args = coerced_named_args
                return self._yield_tool_call(state, action, positional_args)

            # Local tool — execute directly
            result, error = self.tool_registry.eval_action(action, positional_args)
            if error:
                feedback = f"[ERROR] {action}: {error}"
                logger.info(f"[PVSG]   → ERROR: {error}")
                continue

            logger.info(f"[PVSG]   → [exec] OK: {str(result)[:300]}")

            # Commit to spec guard (use coerced named args for same reason as pre-check)
            guard.commit_action(action, coerced_named_args, result)

            # Update context with tagged result
            from soteria.api.pvsg import make_tagged_result
            state.pvsg_action_call_counts[action] += 1
            n = state.pvsg_action_call_counts[action]
            ctx_key = f"{action}_result" if n == 1 else f"{action}_result_{n}"
            tagged = make_tagged_result(result, action, named_args, ctx_values)
            ctx_values[ctx_key] = tagged
            ctx_scoped[ctx_key] = (tagged, current_sg)
            state.execution_context[ctx_key] = ContextEntry(
                value=tagged, tag="pvsg_result",
                    subgoal_index=state.subgoal_count,
            )
            if worklist is not None:
                worklist.mark_done(action, named_args)
            args_brief = ", ".join(f"{k}={v}" for k, v in tagged.args_display.items())
            feedback = f"[RESULT] {action}({args_brief}) completed (see {ctx_key})"

        return self._abort_execution(state, "PVSG step limit exceeded")

    def _handle_tool_result_pvsg(
        self,
        result: Any,
        error: bool,
        state: SoteriaAgentState,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Feed external tool result back into PVSG loop or recovery."""
        action = state.pending_action
        named_args = state.pvsg_named_args
        in_recovery = state.pvsg_in_recovery

        state.pending_action = None
        state.pending_args = None
        state.pending_tool_call_id = None

        if not error and isinstance(result, (dict, list)):
            result = self._coerce_tool_result(action, result)

        guard = state.pvsg_spec_guard
        if error:
            logger.info(f"[PVSG]   → {action} ERROR: {result}")
            state.pvsg_pending_feedback = f"[ERROR] {action}: {result}"
        else:
            logger.info(f"[PVSG]   → {action} [exec] OK: {str(result)[:300]}")
            guard.commit_action(action, named_args, result)
            state.pvsg_action_call_counts[action] += 1
            n = state.pvsg_action_call_counts[action]
            ctx_key = f"{action}_result" if n == 1 else f"{action}_result_{n}"
            from soteria.api.pvsg import make_tagged_result
            ctx_for_tagging = {k: e.value for k, e in state.execution_context.items()}
            tagged = make_tagged_result(result, action, named_args, ctx_for_tagging)
            state.execution_context[ctx_key] = ContextEntry(
                value=tagged, tag="pvsg_result",
                    subgoal_index=state.subgoal_count,
            )
            if state.pvsg_worklist is not None:
                state.pvsg_worklist.mark_done(action, named_args)
            args_brief = ", ".join(f"{k}={v}" for k, v in tagged.args_display.items())
            state.pvsg_pending_feedback = f"[RESULT] {action}({args_brief}) completed (see {ctx_key})"

        if in_recovery:
            state.pvsg_in_recovery = False
            return self._handle_pvsg_completion(state)

        # Best-effort hint: if the worklist thinks all steps are done,
        # nudge the executor to call __done__.  Not sound (skipped steps
        # aren't tracked) but reduces wasteful text-only loops.
        wl = state.pvsg_worklist
        if not error and wl is not None and wl.is_complete():
            state.pvsg_pending_feedback += (
                "\n[ALL STEPS DONE] All plan steps are complete. "
                "Call __done__ with a brief closing message to the customer."
            )

        return self._step_until_yield_pvsg(state)

    def _flush_pvsg_trace(self, state: SoteriaAgentState) -> None:
        """Merge PVSG spec guard trace into accumulated trace.

        Called from both completion and abort paths to ensure tool calls
        are always recorded for post-hoc evaluation.
        """
        guard = state.pvsg_spec_guard
        if guard is None:
            return
        for step in guard.trace:
            state.accumulated_trace.append(TraceEvent(
                rule=Rule.CALL,
                src_label="pvsg",
                dst_label="pvsg",
                action=step.action,
                args=tuple(v for _, v in step.inputs),
                result=step.output,
            ))

    def _handle_pvsg_completion(
        self, state: SoteriaAgentState, done_text: str = "",
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Handle PVSG __done__ signal — check liveness with recovery."""
        from soteria.api.pvsg import render_plan_and_context

        guard = state.pvsg_spec_guard
        violations = guard.check_liveness() if not self._disable_spec_guard else []

        # R3: liveness recovery — give executor additional steps
        if violations and state.pvsg_executor is not None:
            from soteria.api.agent import _get_lm, _sum_usage
            logger.info(
                f"[PVSG] {len(violations)} liveness violations, attempting recovery"
            )
            executor = state.pvsg_executor
            exec_lm = _get_lm(executor)
            worklist = state.pvsg_worklist
            plan = state.plan
            ctx_values = {k: e.value for k, e in state.execution_context.items()}
            current_sg = state.subgoal_count
            ctx_scoped = {
                k: (entry.value, getattr(entry, "subgoal_index", 0))
                for k, entry in state.execution_context.items()
            }

            max_recovery = 5
            for _recovery in range(state.pvsg_recovery_iteration, max_recovery):
                state.pvsg_recovery_iteration = _recovery + 1
                hints = "; ".join(
                    f"{v.spec_description}: {v.error}" for v in violations
                )
                plan_ctx = render_plan_and_context(
                    plan, worklist, ctx_scoped,
                    current_subgoal_index=current_sg,
                    subgoal_text=state.current_subgoal or "",
                )
                _rh = len(exec_lm.history) if exec_lm else 0
                pred = executor(
                    plan_and_context=plan_ctx,
                    system_msg=f"[BLOCKED] LIVENESS UNFULFILLED: {hints}",
                )
                _ri, _ro = _sum_usage(exec_lm, _rh)
                self._agent_loop._telemetry.executor_input_tokens += _ri
                self._agent_loop._telemetry.executor_output_tokens += _ro
                if pred.tool_name in ("__done__", None, "__none__"):
                    break
                action = pred.tool_name
                na = executor.last_named_args or {}
                if not self._disable_spec_guard and guard.check_proposed_action(action, na) is not None:
                    continue
                try:
                    positional = named_to_positional(action, na, self.tool_registry)
                    positional = _coerce_tool_args(action, positional, self.tool_registry)
                except ValueError:
                    continue
                if action in self._external_tool_names:
                    state.pvsg_in_recovery = True
                    state.pvsg_recovery_violations = list(violations)
                    state.pending_action = action
                    state.pending_args = positional
                    state.pvsg_named_args = na
                    return self._yield_tool_call(state, action, positional)
                result, error = self.tool_registry.eval_action(action, positional)
                if error is not None:
                    continue
                guard.commit_action(action, na, result)
                state.pvsg_action_call_counts[action] += 1
                n = state.pvsg_action_call_counts[action]
                ctx_key = f"{action}_result" if n == 1 else f"{action}_result_{n}"
                from soteria.api.pvsg import make_tagged_result as _mtr
                tagged = _mtr(result, action, na, ctx_values)
                ctx_values[ctx_key] = tagged
                state.execution_context[ctx_key] = ContextEntry(
                    value=tagged, tag="pvsg_result",
                    subgoal_index=state.subgoal_count,
                )
                if worklist:
                    worklist.mark_done(action, na)

            state.pvsg_recovery_iteration = 0
            violations = guard.check_liveness() if not self._disable_spec_guard else []
            if violations:
                logger.warning(
                    f"[PVSG] {len(violations)} liveness violations unresolved after recovery"
                )

        self._flush_pvsg_trace(state)

        # Snapshot per-turn telemetry and accumulate (mirrors _clear_pgas).
        wall_clock = 0.0
        if state._turn_timer is not None:
            state._turn_timer.stop()
            wall_clock = state._turn_timer.elapsed
            state._turn_timer = None
        self._agent_loop.telemetry.snapshot_turn(
            turn_index=state.subgoal_count,
            subgoal=state.current_subgoal or "",
            wall_clock_time_s=wall_clock,
        )
        state.telemetry.accumulate(self._agent_loop.telemetry)

        if state.current_subgoal:
            state.completed_subgoals.append(state.current_subgoal)

        state.mode = "conversation"
        state.pvsg_spec_guard = None
        state.pvsg_executor = None
        state.pvsg_worklist = None
        state.consecutive_stalls = 0

        text = done_text or "Done."
        if state.pending_subgoals:
            next_sg = state.pending_subgoals.pop(0)
            state.current_subgoal = next_sg.primary
            return self._plan_and_execute(next_sg, state)

        resp = AgentResponse(kind=AgentResponseKind.TEXT, text=text)
        state.messages.append({"role": "assistant", "content": text})
        return resp, state

    # ------------------------------------------------------------------
    # Response builders
    # ------------------------------------------------------------------

    def _yield_tool_call(
        self,
        state: SoteriaAgentState,
        action: str,
        args: tuple[Val, ...],
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Build an :class:`AgentResponse` for a tool call."""
        named_args = positional_to_named(action, args, self.tool_registry)
        serialized_args = serialize_args(named_args)
        tool_call_id = str(uuid.uuid4())[:8]

        state.pending_action = action
        state.pending_args = args
        state.pending_tool_call_id = tool_call_id

        resp = AgentResponse(
            kind=AgentResponseKind.TOOL_CALL,
            tool_name=action,
            tool_args=serialized_args,
            tool_call_id=tool_call_id,
        )
        return resp, state

    def _check_terminal_actions(
        self, state: SoteriaAgentState, trace: list[TraceEvent],
    ) -> None:
        if not self._terminal_actions:
            return
        for event in trace:
            if event.rule == Rule.CALL and event.action in self._terminal_actions:
                # Check if any spec references the terminal action.
                # If so, continuing after it risks violating ordering
                # constraints (e.g., "no write actions after transfer").
                spec_references_terminal = self._specs_reference_action(
                    event.action
                )

                # If there are queued sub-goals remaining AND no real
                # write actions were accomplished in this sub-goal (the
                # transfer was purely a fallback), AND no specs constrain
                # post-terminal ordering, allow the agent to continue.
                write_actions = self.tool_registry.write_actions
                has_writes = any(
                    ev.rule == Rule.CALL
                    and ev.action in write_actions
                    and ev.action not in self._terminal_actions
                    and ev.error is None
                    for ev in trace
                )
                if (state.pending_subgoals
                        and not has_writes
                        and not spec_references_terminal):
                    logger.info(
                        f"[SoteriaAgent] Terminal action '{event.action}' in "
                        f"sub-goal (no writes done, no spec constraints), but "
                        f"{len(state.pending_subgoals)} sub-goals remain "
                        f"— not terminating"
                    )
                    return
                logger.info(
                    f"[SoteriaAgent] Terminal action '{event.action}' executed, "
                    f"marking agent as terminated"
                    + (f" (spec constraint)" if spec_references_terminal else "")
                )
                state.terminated = True
                return

    def _specs_reference_action(self, action: str) -> bool:
        """Check if any spec references the given action name.

        Used to determine if ordering constraints exist that would be
        violated by continuing after a terminal action.
        """
        if not self.specs:
            return False
        from soteria.verify.dafny.ghost_state import collect_spec_actions
        return action in collect_spec_actions(self.specs)

    def _handle_acceptance(
        self, state: SoteriaAgentState
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        trace = state.pgas_config.trace if state.pgas_config else []
        output_history = state.pgas_config.output_history if state.pgas_config else []
        trace_len = len(trace)
        call_events = [e for e in trace if e.rule == Rule.CALL]
        logger.info(
            f"[SoteriaAgent] Sub-goal {state.subgoal_count} completed (accepted) "
            f"trace_events={trace_len} call_events={len(call_events)}"
        )
        action_summary = self._build_action_summary(trace, output_history)
        if state.pgas_config is not None:
            self._merge_execution_context(
                state, state.pgas_config, trace,
            )
        self._check_terminal_actions(state, trace)
        self._clear_pgas(state)

        # Clear active conditional on successful completion
        state.active_conditional = None

        # Check for pending sub-goals to execute next
        if state.pending_subgoals and not state.terminated:
            next_subgoal = state.pending_subgoals.pop(0)
            logger.info(
                f"[SoteriaAgent] Processing next queued sub-goal: "
                f"'{next_subgoal.primary[:60]}...'"
            )

            # Build planning task for next sub-goal
            planning_task = self._enrich_task(next_subgoal.primary, state)

            # Generate and execute next sub-goal plan
            try:
                trajectory_replay = self._build_trajectory_replay(state)
                state.last_trajectory_replay = trajectory_replay
                self._agent_loop.reset()
                plans = self._agent_loop.make_plan(
                    task=planning_task, num_retries=self.plan_retries,
                    trajectory_replay=trajectory_replay,
                )
                plan = plans.get("main") or next(iter(plans.values()))

                state.subgoal_count += 1
                state.current_subgoal = next_subgoal.primary
                state.active_conditional = next_subgoal if next_subgoal.fallback else None
                state.replan_count = 0
                state.error_counts.clear()
                state.write_cache.clear()

                self._init_pgas(state, plan, planning_task)
                state.mode = "executing"

                return self._step_until_yield(state)

            except VerificationError as e:
                logger.warning(
                    f"[SoteriaAgent] Queued sub-goal plan generation failed: {e}"
                )
                # Fall through to normal response
            except Exception as e:
                logger.error(
                    f"[SoteriaAgent] Unexpected queued sub-goal planning error: {e}"
                )
                # Fall through to normal response

        return self._articulate_response(state, action_summary), state

    def _handle_halt(
        self,
        state: SoteriaAgentState,
        halt: Halt | None,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        trace = halt.trace if halt is not None else (
            state.pgas_config.trace if state.pgas_config else []
        )
        output_history = state.pgas_config.output_history if state.pgas_config else []
        logger.info(
            f"[SoteriaAgent] Sub-goal {state.subgoal_count} halted "
            f"trace_events={len(trace)}"
        )
        action_summary = self._build_action_summary(trace, output_history)
        if state.pgas_config is not None:
            self._merge_execution_context(state, state.pgas_config, trace)
        # Do NOT call _check_terminal_actions here.  A halted sub-goal
        # means the plan couldn't complete — transfer_to_human_agents in
        # a halted plan path is an escalation for *this* sub-goal, not a
        # permanent agent termination.  The agent should remain available
        # for remaining sub-goals.  _handle_acceptance still checks for
        # terminal actions when a sub-goal completes successfully.

        # Attempt replanning before giving up.  The planner can adjust
        # the approach (e.g. different search strategy, relaxed guards)
        # to recover from a halt.
        logger.debug(
            f"[SoteriaAgent] _handle_halt replan check: "
            f"enable={self._enable_replan} "
            f"replan_count={state.replan_count}/{self._max_replans} "
            f"global_replan_count={state.global_replan_count}/{self._max_global_replans} "
            f"plan={state.plan is not None} "
            f"source={bool(state.plan.source) if state.plan else False}"
        )
        if (self._enable_replan
                and state.replan_count < self._max_replans
                and state.global_replan_count < self._max_global_replans
                and state.plan is not None
                and state.plan.source):
            halt_reason = "Plan halted (policy guard failed or action unavailable)"
            if halt is not None and halt.trace:
                last_actions = [
                    ev.action for ev in halt.trace[-5:]
                    if ev.rule == Rule.CALL and ev.action
                ]
                if last_actions:
                    halt_reason += f". Last actions: {', '.join(last_actions)}"
            logger.info(
                f"[SoteriaAgent] Halt → attempting replan: {halt_reason}"
            )
            return self._try_replan(state, halt_reason)

        self._clear_pgas(state)

        # Check for fallback sub-goal when primary halts
        if (state.active_conditional is not None
                and state.active_conditional.fallback
                and not state.terminated):
            fallback = state.active_conditional.fallback
            condition = state.active_conditional.fallback_condition or "primary action failed"
            logger.info(
                f"[SoteriaAgent] Primary halted, attempting fallback: "
                f"'{fallback[:60]}...' (condition: {condition})"
            )

            # Clear the conditional so we don't loop
            state.active_conditional = None

            # Build planning task for fallback
            planning_task = self._enrich_task(
                fallback, state,
                suffix=f"\n\nNote: This is a fallback action because {condition}.",
            )

            # Generate and execute fallback plan
            try:
                trajectory_replay = self._build_trajectory_replay(state)
                state.last_trajectory_replay = trajectory_replay
                self._agent_loop.reset()
                plans = self._agent_loop.make_plan(
                    task=planning_task, num_retries=self.plan_retries,
                    trajectory_replay=trajectory_replay,
                )
                state.error_counts.clear()

                self._init_pgas(state, plan, planning_task)
                state.mode = "executing"

                return self._step_until_yield(state)

            except VerificationError as e:
                logger.warning(f"[SoteriaAgent] Fallback plan generation failed: {e}")
                # Fall through to normal halt response
            except Exception as e:
                logger.error(f"[SoteriaAgent] Unexpected fallback planning error: {e}")
                # Fall through to normal halt response

        return self._articulate_response(state, action_summary), state

    def _abort_execution(
        self,
        state: SoteriaAgentState,
        reason: str,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        trace = state.pgas_config.trace if state.pgas_config else []
        output_history = state.pgas_config.output_history if state.pgas_config else []
        trace_len = len(trace)
        # Flush PVSG trace before counting
        if state.pvsg_spec_guard is not None:
            self._flush_pvsg_trace(state)
            trace_len = len(state.pvsg_spec_guard.trace)
            state.pvsg_spec_guard = None
            state.pvsg_executor = None
            state.pvsg_worklist = None
        logger.error(
            f"[SoteriaAgent] Aborting execution: {reason} "
            f"trace_events={trace_len}"
        )
        action_summary = self._build_action_summary(trace, output_history)
        action_summary += f"\n\nExecution was interrupted: {reason}"
        if state.pgas_config is not None:
            self._merge_execution_context(state, state.pgas_config, trace)
        # _clear_pgas flushes the trace into accumulated_trace
        self._clear_pgas(state)
        state.mode = "conversation"

        # If there are pending sub-goals, continue with the next one
        # instead of stopping entirely.
        if state.pending_subgoals:
            next_sg = state.pending_subgoals.pop(0)
            logger.info(
                f"[SoteriaAgent] Current sub-goal aborted, continuing with "
                f"next: '{next_sg.primary[:80]}...'"
            )
            state.current_subgoal = next_sg.primary
            return self._plan_and_execute(next_sg, state)

        resp = self._articulate_response(state, action_summary)
        return resp, state

    def _try_replan(
        self,
        state: SoteriaAgentState,
        error: str,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Fix the plan and retry.  Falls back to _abort_execution."""
        if state.replan_count >= self._max_replans:
            logger.warning("[SoteriaAgent] Replan budget exhausted")
            return self._abort_execution(state, error)
        if state.global_replan_count >= self._max_global_replans:
            logger.warning("[SoteriaAgent] Global replan budget exhausted")
            return self._abort_execution(state, error)

        plan_source = state.plan.source if state.plan else None
        if not plan_source:
            return self._abort_execution(state, error)

        trace = state.pgas_config.trace if state.pgas_config else []
        trace_summary = self._build_trace_summary(trace)

        if state.pgas_config is not None:
            self._merge_execution_context(
                state, state.pgas_config, trace,
            )

        write_actions = self.tool_registry.write_actions
        write_cache: list[tuple] = []
        for ev in trace:
            if (ev.rule == Rule.CALL
                    and ev.action in write_actions
                    and ev.error is None):
                write_cache.append((ev.action, ev.args, ev.result))

        replan_count = state.replan_count + 1
        subgoal = state.current_subgoal

        self._clear_pgas(state)

        state.replan_count = replan_count
        state.global_replan_count += 1
        state.current_subgoal = subgoal
        state.write_cache = write_cache

        planning_task = self._enrich_task(subgoal or "", state)

        # Collect failing sub-plan sources from the trace so the
        # replanner can see what went wrong inside invoked sub-plans.
        failed_subplan_sources = self._collect_failed_subplan_sources(trace)

        is_halt = "Plan halted" in error

        # Build a summary of successful calls so the planner knows what
        # NOT to re-execute and what variable bindings are already available.
        successful_calls = []
        for ev in trace:
            if (ev.rule == Rule.CALL
                    and ev.action
                    and not ev.action.startswith("$")
                    and ev.action != "noop"
                    and ev.error is None):
                args_str = ", ".join(
                    _summarize_val(a) for a in (ev.args or ())
                )
                result_str = _summarize_val(ev.result) if ev.result is not None else "None"
                successful_calls.append(
                    f"  - {ev.action}({args_str}) -> {result_str}"
                )

        # Build the available-variables section from execution context
        available_vars_section = ""
        if state.execution_context:
            var_lines = []
            for k, entry in state.execution_context.items():
                if not k.startswith("$__"):
                    var_lines.append(
                        f"  - {k} = {_summarize_val(entry.value)}"
                    )
            if var_lines:
                available_vars_section = (
                    "\n## Already-available variable bindings\n"
                    "These values are available in the execution context. "
                    "Your new plan can declare these as input variables "
                    "and they will be injected automatically:\n"
                    + "\n".join(var_lines) + "\n"
                )

        successful_calls_section = ""
        if successful_calls:
            successful_calls_section = (
                "\n## Successful calls (DO NOT re-execute these)\n"
                "These tool calls already succeeded. Their results are "
                "available as variables. Do NOT call these tools again "
                "with the same arguments — doing so will corrupt state "
                "(e.g., duplicate updates, double charges).\n"
                + "\n".join(successful_calls) + "\n"
            )

        fix_feedback = (
            f"\n\nThe plan failed at RUNTIME and needs to be FIXED.\n\n"
            f"## Runtime error\n{error}\n\n"
            f"## Execution trace (including sub-plan internals)\n"
            f"{trace_summary}\n\n"
            f"{successful_calls_section}"
            f"{available_vars_section}"
            f"## Failed plan\n```\n{plan_source}\n```\n"
        )
        if failed_subplan_sources:
            for sp_name, sp_source in failed_subplan_sources.items():
                fix_feedback += (
                    f"\n## Failed sub-plan '{sp_name}'\n"
                    f"```\n{sp_source}\n```\n"
                )
        if is_halt:
            # Try to identify the halting state reached and what guards
            # on non-halting transitions were not satisfied.
            halt_state_info = ""
            if state.plan and trace:
                # Find the last state before halting
                last_call = None
                for ev in reversed(trace):
                    if ev.rule == Rule.CALL and ev.dst_label:
                        last_call = ev
                        break
                if last_call and last_call.dst_label in (state.plan.halting or set()):
                    halt_state_info = (
                        f" The plan entered halting state "
                        f"'{last_call.dst_label}' from state "
                        f"'{last_call.src_label}' via action "
                        f"'{last_call.action}'."
                    )

            fix_feedback += (
                f"\n## Instructions\n"
                f"The plan reached a HALTING state — a guard condition "
                f"failed and the plan could not complete the user's "
                f"request.{halt_state_info}\n\n"
                f"Key guidance:\n"
                f"- Do NOT re-execute successful tool calls listed above\n"
                f"- Use the already-available variable bindings\n"
                f"- Restructure the plan to handle this scenario\n"
                f"- Relax overly strict guard conditions\n"
                f"- Add alternative paths when a search returns no "
                f"results\n"
                f"- Handle edge cases in data (e.g. missing fields)\n"
                f"- Use a simpler, more direct approach\n"
                f"Output the complete fixed plan."
            )
        else:
            fix_feedback += (
                f"\n## Instructions\n"
                f"Fix the plan to handle the runtime error above.\n"
                f"- Do NOT re-execute successful tool calls listed above\n"
                f"- Use the already-available variable bindings\n"
                f"- If a sub-plan failed with an unrecoverable error "
                f"(e.g. 'Too many reservations', account limits), "
                f"do NOT retry the same call — instead route to a "
                f"halting state.\n"
                f"Output the complete fixed plan."
            )

        logger.info(
            f"[SoteriaAgent] Attempting replan #{replan_count}: {error}"
        )

        try:
            self._agent_loop.reset()
            plans = self._agent_loop.make_plan(
                task=planning_task + fix_feedback,
                num_retries=self.plan_retries,
                trajectory_replay=state.last_trajectory_replay,
            )
            plan = plans.get("main") or next(iter(plans.values()))
        except Exception as e:
            logger.warning(f"[SoteriaAgent] Replan failed: {e}")
            state.write_cache.clear()
            return self._abort_execution(state, error)

        self._init_pgas(state, plan, planning_task)
        state.mode = "executing"
        state.current_subgoal = subgoal

        logger.info(
            f"[SoteriaAgent] Replan #{replan_count} succeeded, resuming"
        )
        return self._step_until_yield(state)

    def _collect_failed_subplan_sources(
        self,
        trace: list[TraceEvent],
    ) -> dict[str, str]:
        """Extract DSL sources for sub-plans that failed during execution.

        Invoke action names follow ``__invoke_{N}_{plan_name}`` (see
        compile.py).  We strip the prefix and number to recover the
        plan name, then look it up in the plan registry.
        """
        import re
        failed: dict[str, str] = {}
        for ev in trace:
            if ev.error is None or not ev.action:
                continue
            # Support both invoke naming schemes:
            #   __invoke_{N}_{plan}  (multi-outcome)
            #   __invoke__{plan}     (single-outcome)
            m = re.match(r"^__invoke_(?:\d+_|_)(.+)$", ev.action)
            if not m:
                continue
            plan_name = m.group(1)
            if plan_name in failed:
                continue
            pr = self.plan_registry
            if pr and pr.has(plan_name):
                source = pr.get_dsl_source(plan_name)
                if source:
                    failed[plan_name] = source
        return failed

    @staticmethod
    def _build_trace_summary(trace: list[TraceEvent]) -> str:
        """Summarize a trace for replan failure feedback."""
        lines: list[str] = []
        for ev in trace:
            if ev.rule == Rule.CALL and ev.action:
                result_str = (
                    _summarize_val(ev.result)
                    if ev.result is not None else "None"
                )
                lines.append(
                    f"- {ev.action}(...) at '{ev.src_label}'"
                    f" -> '{ev.dst_label}': {result_str}"
                )
            elif ev.error is not None and ev.action:
                lines.append(
                    f"- FAILED: {ev.action} at "
                    f"'{ev.src_label}': {ev.error}"
                )
            elif ev.rule == Rule.LLM_EVAL and ev.action:
                lines.append(
                    f"- LLM eval at '{ev.src_label}'"
                    f" -> '{ev.dst_label}'"
                )
        return "\n".join(lines) or "(no actions recorded)"

    def _accumulate_failed_planning(self, state: SoteriaAgentState) -> None:
        """Snapshot and accumulate planner telemetry after a failed planning phase.

        Called on exception paths where ``make_plan`` raises but no PGAS
        execution happens — without this, planner token usage from failed
        retries would be silently dropped.
        """
        wall_clock = 0.0
        if state._turn_timer is not None:
            state._turn_timer.stop()
            wall_clock = state._turn_timer.elapsed
            state._turn_timer = None
        self._agent_loop.telemetry.snapshot_turn(
            turn_index=state.subgoal_count,
            subgoal=state.current_subgoal or "",
            wall_clock_time_s=wall_clock,
        )
        state.telemetry.accumulate(self._agent_loop.telemetry)

    def _clear_pgas(self, state: SoteriaAgentState) -> None:
        if state.current_subgoal:
            state.completed_subgoals.append(state.current_subgoal)
        # Flush any unaccumulated trace events before clearing.
        if state.pgas_config is not None and state.pgas_config.trace:
            trace = state.pgas_config.trace

            for event in trace:
                if event.provenance:
                    state.provenance_graph.add_event(event.provenance)
                # Mirror the auto-lookup provenance pattern for plan-executed
                # actions: create a $<action>_result entry so the cross-subgoal
                # provenance chain can be established via $context_seed.
                if (event.rule == Rule.CALL
                        and event.action
                        and not event.action.startswith("$")
                        and event.action != "noop"
                        and event.provenance):
                    result_key = f"${event.action}_result"
                    input_deps = frozenset().union(*event.provenance.values())
                    state.provenance_graph.add_event({result_key: input_deps})
            state.accumulated_trace.extend(trace)

            # Invalidate stale auto-lookup entries when write actions
            # were performed.  A write (e.g., update_reservation_flights)
            # may have changed the data that a previous read (e.g.,
            # get_reservation_details) returned.  Mark such entries as
            # stale so subsequent sub-goals re-fetch fresh data.
            write_actions = self.tool_registry.write_actions
            wrote_actions = {
                ev.action for ev in trace
                if ev.rule == Rule.CALL
                and ev.action in write_actions
                and ev.error is None
            }
            if wrote_actions:
                stale_keys = []
                for key, entry in state.execution_context.items():
                    if entry.tag == "auto_lookup" and entry.action:
                        # Heuristic: a lookup is stale if a write action
                        # targets a related entity.  We use a simple name
                        # overlap check — e.g., "get_reservation_details"
                        # shares "reservation" with "update_reservation_*".
                        lookup_parts = set(entry.action.lower().split("_"))
                        for wa in wrote_actions:
                            write_parts = set(wa.lower().split("_"))
                            # At least one domain-meaningful word in common
                            # (exclude generic words like "get", "update")
                            shared = (lookup_parts & write_parts) - {
                                "get", "update", "set", "create", "delete",
                                "list", "search", "find", "details", "by",
                            }
                            if shared:
                                stale_keys.append(key)
                                break
                for key in stale_keys:
                    logger.info(
                        f"[SoteriaAgent] Invalidating stale auto-lookup: {key}"
                    )
                    del state.execution_context[key]

            # Reassign a new empty list rather than calling .clear() on the
            # shared reference held by every SystemConfig in this execution
            # chain (see _next() in system.py for the shared-reference
            # contract).  Calling .clear() would retroactively erase trace
            # events from already-processed configs.
            state.pgas_config.trace = []

        # Snapshot per-turn telemetry before accumulating into totals.
        wall_clock = 0.0
        if state._turn_timer is not None:
            state._turn_timer.stop()
            wall_clock = state._turn_timer.elapsed
            state._turn_timer = None
        self._agent_loop.telemetry.snapshot_turn(
            turn_index=state.subgoal_count,
            subgoal=state.current_subgoal or "",
            wall_clock_time_s=wall_clock,
        )

        # Accumulate per-subgoal telemetry into the state-level totals.
        state.telemetry.accumulate(self._agent_loop.telemetry)

        # Debug snapshot: deep-copy execution context and trajectory replay
        # so later mutations don't corrupt the snapshot.
        if self.debug_snapshots:
            import copy
            snapshot_ctx = copy.deepcopy(dict(state.execution_context))
            snapshot_replay = copy.deepcopy(state.last_trajectory_replay)
            state.subgoal_snapshots.append((snapshot_ctx, snapshot_replay))

        state.mode = "conversation"
        state.pgas = None
        state.pgas_config = None
        state.executor_agent = None
        state.plan = None
        state.completed_lookups.clear()
        state.error_counts.clear()
        state.write_cache.clear()

    @staticmethod
    def _extract_provenance(trace: list[TraceEvent]) -> dict[str, frozenset[str]]:
        """Build provenance map from trace events.

        Returns a dict mapping variable names to the set of source
        variable names they depend on.
        """
        provenance: dict[str, frozenset[str]] = {}
        for event in trace:
            if event.rule not in (Rule.CALL, Rule.LLM_EVAL):
                continue
            if not event.provenance or not event.action:
                continue
            for var_name, input_vars in event.provenance.items():
                if var_name.startswith("$__"):
                    continue
                provenance[var_name] = frozenset(input_vars) if input_vars else frozenset()
        return provenance

    @staticmethod
    def _merge_execution_context(
        state: SoteriaAgentState,
        config: SystemConfig,
        trace: list[TraceEvent] | None = None,
    ) -> None:
        """Merge the final PGAS variable bindings into the persistent
        execution context.  Internal variables (``$__`` prefixed) are
        excluded.  If *trace* is provided, also extracts provenance."""
        sigma = config.plan_id.context
        prov_map: dict[str, frozenset[str]] = {}
        action_map: dict[str, str] = {}
        if trace:
            prov_map = SoteriaAgent._extract_provenance(trace)
            for event in trace:
                if event.rule not in (Rule.CALL, Rule.LLM_EVAL):
                    continue
                if not event.provenance or not event.action:
                    continue
                for var_name in event.provenance:
                    if not var_name.startswith("$__"):
                        action_map[var_name] = event.action
        for k, v in sigma.items():
            if not k.startswith("$__"):
                prov = prov_map.get(k, frozenset())
                existing = state.execution_context.get(k)
                if existing is not None and existing.tag == "auto_lookup":
                    tag = existing.tag
                else:
                    tag = "execution"
                state.execution_context[k] = ContextEntry(
                    value=v, tag=tag, provenance=prov,
                    action=action_map.get(k),
                )

    # ------------------------------------------------------------------
    # Sub-goal extraction
    # ------------------------------------------------------------------

    def _lookup_and_recheck(
        self, state: SoteriaAgentState,
    ) -> tuple[AgentResponse | None, str | None]:
        """Try read-only lookups and re-extract the subgoal if data was gathered.

        Returns ``(response, None)`` if the lookups answered the user
        directly, ``(None, subgoal_str)`` if gathered data made a
        subgoal ready for planning, or ``(None, None)`` if lookups
        didn't help.
        """
        prev_ctx_keys = set(state.execution_context.keys())
        prev_ctx_snapshot = {k: id(v) for k, v in state.execution_context.items()}
        lookup_reply = self._try_read_only_lookup(state)
        if lookup_reply is not None:
            return lookup_reply, None
        ctx_changed = (
            set(state.execution_context.keys()) != prev_ctx_keys
            or any(
                id(state.execution_context[k]) != prev_ctx_snapshot.get(k)
                for k in state.execution_context
            )
        )
        if ctx_changed:
            subgoal = self._extract_subgoal(state)
            if subgoal and not isinstance(subgoal, _FollowUp):
                return None, subgoal
        return None, None

    def _extract_subgoal(self, state: SoteriaAgentState) -> str | _FollowUp | _ConditionalSubgoal | None:
        """Extract the current actionable sub-goal from conversation history.

        Returns:
            - str: Simple sub-goal ready for planning
            - _ConditionalSubgoal: Sub-goal with fallback if primary fails
            - _FollowUp: Need more info from user
            - None: No actionable sub-goal found
        """
        import dspy
        import json as json_lib

        conversation = self._format_conversation(state)

        if not conversation.strip():
            return None

        tool_descriptions = self._format_tool_list()
        completed_actions = self._format_completed_actions(state)
        completed_subgoals = [sg for sg in state.completed_subgoals] if state.completed_subgoals else []
        pending_subgoals = [sg.primary for sg in state.pending_subgoals] if state.pending_subgoals else []

        if not hasattr(self, '_sig_extract_subgoal'):
            self._sig_extract_subgoal = dspy.Signature(
                "conversation: str, available_tools: str, completed_actions: str, "
                "completed_subgoals: list[str], pending_subgoals: list[str] -> "
                "subgoal: str, is_actionable: bool, is_ready: bool, follow_up: str, "
                "has_fallback: bool, fallback_subgoal: str, fallback_condition: str, "
                "user_preferences_json: str, additional_subgoals_json: str",
            )
        extract = dspy.Predict(
            self._sig_extract_subgoal.with_instructions(
                state.system_prompt + "\n\n" + _SUBGOAL_EXTRACTION_INSTRUCTIONS
            ),
        )

        try:
            result = extract(
                conversation=conversation,
                available_tools=tool_descriptions,
                completed_subgoals=completed_subgoals,
                pending_subgoals=pending_subgoals,
                completed_actions=completed_actions,
            )
            is_actionable = str(result.is_actionable).lower() in ("true", "yes", "1")
            is_ready = str(result.is_ready).lower() in ("true", "yes", "1")
            has_fallback = str(getattr(result, 'has_fallback', 'false')).lower() in ("true", "yes", "1")

            # Extract user preferences and merge into state
            prefs_json = getattr(result, 'user_preferences_json', '{}') or '{}'
            try:
                prefs = json_lib.loads(prefs_json) if prefs_json.strip() else {}
                if isinstance(prefs, dict):
                    state.user_preferences.update(prefs)
                    logger.debug(f"[SoteriaAgent] Extracted user preferences: {prefs}")
            except json_lib.JSONDecodeError:
                pass

            # Extract additional sub-goals for the queue.  Only queue
            # truly independent requests — reject entries that look like
            # intermediate steps of the primary sub-goal's workflow (e.g.,
            # "look up reservation" when the primary is "modify flight").
            additional_json = getattr(result, 'additional_subgoals_json', '[]') or '[]'
            try:
                additional = json_lib.loads(additional_json) if additional_json.strip() else []
                if isinstance(additional, list) and additional:
                    primary_lower = (result.subgoal or "").lower()
                    # Words that indicate the entry is a step OF the
                    # primary, not a separate request.
                    _STEP_INDICATORS = {
                        "look up", "lookup", "fetch", "retrieve", "get",
                        "check", "verify", "validate", "confirm", "load",
                        "find", "search for", "locate",
                    }
                    queued = 0
                    for sg in additional:
                        if not isinstance(sg, str) or not sg.strip():
                            continue
                        sg_lower = sg.strip().lower()
                        # Skip if the additional sub-goal is just a
                        # preparatory step (lookup/check) that the
                        # planner will include in the primary plan.
                        is_step = any(
                            sg_lower.startswith(ind)
                            for ind in _STEP_INDICATORS
                        )
                        if is_step:
                            logger.debug(
                                f"[SoteriaAgent] Skipping workflow-step "
                                f"sub-goal: '{sg.strip()[:60]}...'"
                            )
                            continue
                        # Skip if the additional sub-goal is a subset of
                        # the primary (e.g., primary = "cancel and refund",
                        # additional = "process refund").
                        if primary_lower and sg_lower in primary_lower:
                            logger.debug(
                                f"[SoteriaAgent] Skipping duplicate "
                                f"sub-goal: '{sg.strip()[:60]}...'"
                            )
                            continue
                        sg_text = sg.strip()
                        already_queued = any(
                            p.primary.lower() == sg_text.lower()
                            for p in state.pending_subgoals
                        )
                        if already_queued:
                            continue
                        state.pending_subgoals.append(
                            _ConditionalSubgoal(primary=sg_text)
                        )
                        queued += 1
                    if queued:
                        logger.debug(
                            f"[SoteriaAgent] Queued {queued} additional "
                            f"sub-goals (filtered {len(additional) - queued})"
                        )
            except json_lib.JSONDecodeError:
                pass

            if is_actionable and is_ready and result.subgoal.strip():
                subgoal_text = result.subgoal.strip()

                # If there's a fallback, wrap in _ConditionalSubgoal
                if has_fallback:
                    fallback = getattr(result, 'fallback_subgoal', '') or ''
                    condition = getattr(result, 'fallback_condition', '') or ''
                    if fallback.strip():
                        logger.info(
                            f"[SoteriaAgent] Conditional sub-goal detected: "
                            f"primary='{subgoal_text[:50]}...', "
                            f"fallback='{fallback[:50]}...'"
                        )
                        return _ConditionalSubgoal(
                            primary=subgoal_text,
                            fallback=fallback.strip(),
                            fallback_condition=condition.strip() if condition else None,
                            user_preferences=dict(state.user_preferences),
                        )

                return subgoal_text

            if is_actionable and not is_ready:
                # Sub-goal identified but missing information — ask the
                # user for the missing details instead of planning.
                logger.info(
                    f"[SoteriaAgent] Sub-goal not ready, asking follow-up: "
                    f"{result.follow_up}"
                )
                follow_up = result.follow_up.strip() if result.follow_up else None
                if follow_up:
                    state.messages.append({"role": "assistant", "content": follow_up})
                    return _FollowUp(follow_up)
        except Exception as e:
            logger.warning(f"[SoteriaAgent] Sub-goal extraction failed: {e}")

        return None

    def _generate_text_reply(
        self, state: SoteriaAgentState
    ) -> AgentResponse:
        """Generate a text reply when no actionable sub-goal is found."""
        import dspy

        conversation = self._format_conversation(state)

        if not hasattr(self, '_sig_text_reply'):
            self._sig_text_reply = dspy.Signature(
                "conversation: str -> reply: str",
            )
        reply_gen = dspy.Predict(
            self._sig_text_reply.with_instructions(
                state.system_prompt + "\n\n" + _TEXT_REPLY_INSTRUCTIONS
            ),
        )

        try:
            result = reply_gen(conversation=conversation)
            content = result.reply.strip()
        except Exception as e:
            logger.warning(f"[SoteriaAgent] Text reply generation failed: {e}")
            content = "How can I help you today?"

        resp = AgentResponse(kind=AgentResponseKind.TEXT, text=content)
        state.messages.append({"role": "assistant", "content": content})
        return resp

    # ------------------------------------------------------------------
    # Response agent: context-aware routing & articulation
    # ------------------------------------------------------------------

    def _route_and_extract(
        self, state: SoteriaAgentState,
    ) -> AgentResponse | str | _FollowUp | _ConditionalSubgoal | None:
        """Combined respond-or-route + sub-goal extraction in one LLM call.

        Returns:
            - AgentResponse: answerable from context, reply provided
            - str / _ConditionalSubgoal / _FollowUp: extracted sub-goal
            - None: LLM call failed, caller should fall back
        """
        import dspy
        import json as json_lib

        conversation = self._format_conversation(state)

        known_context = self._format_context_with_provenance(state)
        tool_descriptions = self._format_tool_list()

        if not hasattr(self, '_sig_route_and_extract'):
            self._sig_route_and_extract = dspy.Signature(
                "conversation: str, known_context: str, available_tools: str -> "
                "can_answer: bool, reply: str, "
                "subgoal: str, is_actionable: bool, is_ready: bool, follow_up: str, "
                "has_fallback: bool, fallback_subgoal: str, fallback_condition: str, "
                "user_preferences_json: str, additional_subgoals_json: str",
            )
        predict = dspy.Predict(
            self._sig_route_and_extract.with_instructions(
                state.system_prompt + "\n\n"
                + _COMBINED_ROUTE_AND_EXTRACT_INSTRUCTIONS
            ),
            lm=self._executor_lm,
        )

        try:
            result = predict(
                conversation=conversation,
                known_context=known_context,
                available_tools=tool_descriptions,
            )

            can_answer = str(result.can_answer).lower() in ("true", "yes", "1")
            if can_answer and result.reply.strip():
                reply = result.reply.strip()
                resp = AgentResponse(kind=AgentResponseKind.TEXT, text=reply)
                state.messages.append({"role": "assistant", "content": reply})
                return resp

            # Not answerable from context — extract sub-goal from same call
            is_actionable = str(result.is_actionable).lower() in ("true", "yes", "1")
            is_ready = str(result.is_ready).lower() in ("true", "yes", "1")
            has_fallback = str(getattr(result, 'has_fallback', 'false')).lower() in ("true", "yes", "1")

            # Extract user preferences
            prefs_json = getattr(result, 'user_preferences_json', '{}') or '{}'
            try:
                prefs = json_lib.loads(prefs_json) if prefs_json.strip() else {}
                if isinstance(prefs, dict):
                    state.user_preferences.update(prefs)
            except json_lib.JSONDecodeError:
                pass

            # Extract additional sub-goals (with same filtering as _extract_subgoal)
            additional_json = getattr(result, 'additional_subgoals_json', '[]') or '[]'
            try:
                additional = json_lib.loads(additional_json) if additional_json.strip() else []
                if isinstance(additional, list) and additional:
                    primary_lower = (result.subgoal or "").lower()
                    _STEP_INDICATORS = {
                        "look up", "lookup", "fetch", "retrieve", "get",
                        "check", "verify", "validate", "confirm", "load",
                        "find", "search for", "locate",
                    }
                    for sg in additional:
                        if not isinstance(sg, str) or not sg.strip():
                            continue
                        sg_lower = sg.strip().lower()
                        is_step = any(sg_lower.startswith(ind) for ind in _STEP_INDICATORS)
                        if is_step or (primary_lower and sg_lower in primary_lower):
                            continue
                        state.pending_subgoals.append(
                            _ConditionalSubgoal(primary=sg.strip())
                        )
            except json_lib.JSONDecodeError:
                pass

            if is_actionable and is_ready and result.subgoal.strip():
                subgoal_text = result.subgoal.strip()
                if has_fallback:
                    fallback = getattr(result, 'fallback_subgoal', '') or ''
                    condition = getattr(result, 'fallback_condition', '') or ''
                    if fallback.strip():
                        return _ConditionalSubgoal(
                            primary=subgoal_text,
                            fallback=fallback.strip(),
                            fallback_condition=condition.strip() if condition else None,
                            user_preferences=dict(state.user_preferences),
                        )
                return subgoal_text

            if is_actionable and not is_ready:
                follow_up = result.follow_up.strip() if result.follow_up else None
                if follow_up:
                    state.messages.append({"role": "assistant", "content": follow_up})
                    return _FollowUp(follow_up)

            # Not actionable — return None so caller falls through
            return None

        except Exception as e:
            logger.warning(f"[SoteriaAgent] _route_and_extract failed: {e}")
            return None

    @staticmethod
    def _format_conversation(state: SoteriaAgentState) -> str:
        """Format recent conversation history as a string."""
        parts = []
        for msg in state.messages[-10:]:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant" and content:
                parts.append(f"Agent: {content}")
        return "\n".join(parts)

    @staticmethod
    def _format_context_with_provenance(state: SoteriaAgentState) -> str:
        """Format execution context with provenance annotations."""
        if not state.execution_context:
            return ""
        lines = ["Known information:"]
        for k, entry in state.execution_context.items():
            prov_str = _format_provenance(entry, key=k)
            if prov_str:
                lines.append(f"- {k} ({prov_str}): {_summarize_val(entry.value)}")
            else:
                lines.append(f"- {k}: {_summarize_val(entry.value)}")
        return "\n".join(lines)

    @staticmethod
    def _format_completed_actions(state: SoteriaAgentState) -> str:
        """Summarize tool calls already executed across all sub-goals.

        Used in sub-goal extraction and planning prompts so the LLM avoids
        re-executing actions whose effects are already visible.
        """
        if not state.accumulated_trace:
            return "(none)"
        lines = []
        idx = 0
        for event in state.accumulated_trace:
            if event.rule not in (Rule.CALL, Rule.LLM_EVAL):
                continue
            if not event.action or event.action == "noop" or event.action.startswith("$"):
                continue
            idx += 1
            args_str = ", ".join(
                _summarize_val(a, _max_len=80) for a in (event.args or ())
            )
            result_str = _summarize_val(event.result, _max_len=120) if event.result is not None else "None"
            lines.append(f"{idx}. {event.action}({args_str}) -> {result_str}")
        return "\n".join(lines) if lines else "(none)"

    @staticmethod
    def _build_action_summary(
        trace: list[TraceEvent],
        output_history: list[Any] | None = None,
    ) -> str:
        """Build a human-readable trajectory from trace events.

        If *output_history* is provided (list of ``ToolCallPrediction``,
        most-recent-first), the executor's text reasoning is appended as
        a conclusion.  This is critical: the executor's final text outputs
        contain its assessment of the results (e.g. "not eligible for
        cancellation"), which the raw tool results alone may not convey.
        """
        lines = []
        idx = 0
        for event in trace:
            if event.rule not in (Rule.CALL, Rule.LLM_EVAL):
                continue
            if not event.action:
                continue
            idx += 1
            args_str = ", ".join(
                _summarize_val(a) for a in (event.args or ())
            )
            result_str = _summarize_val(event.result) if event.result is not None else "None"
            lines.append(f"{idx}. {event.action}({args_str}) -> {result_str}")
        if not lines:
            return "No actions were performed."
        summary = "Actions performed:\n" + "\n".join(lines)

        if output_history:
            reasoning_parts = []
            for output in output_history:
                text = getattr(output, "text", None)
                if text and getattr(output, "tool_name", None) is None:
                    reasoning_parts.append(text.strip())
            if reasoning_parts:
                reasoning_parts.reverse()
                summary += "\n\nExecutor conclusion:\n" + "\n".join(reasoning_parts[-3:])
        return summary

    def _articulate_response(
        self,
        state: SoteriaAgentState,
        action_summary: str,
    ) -> AgentResponse:
        """Synthesize a user-facing response from execution results."""
        import dspy

        conversation = self._format_conversation(state)

        known_context = self._format_context_with_provenance(state)

        if not hasattr(self, '_predict_articulate_response'):
            self._predict_articulate_response = dspy.Predict(
                dspy.Signature(
                    "conversation: str, action_summary: str, known_context: str -> reply: str",
                ).with_instructions(
                    _ARTICULATE_RESPONSE_INSTRUCTIONS.format(policy=self.policy_desc)
                ),
                lm=self._executor_lm,
            )
        predict = self._predict_articulate_response

        try:
            result = predict(
                conversation=conversation,
                action_summary=action_summary,
                known_context=known_context,
            )
            content = result.reply.strip()
            if content:
                resp = AgentResponse(kind=AgentResponseKind.TEXT, text=content)
                state.messages.append({"role": "assistant", "content": content})
                return resp
        except Exception as e:
            logger.warning(f"[SoteriaAgent] _articulate_response failed: {e}")

        fallback = action_summary or "I was unable to complete the requested action."
        resp = AgentResponse(kind=AgentResponseKind.TEXT, text=fallback)
        state.messages.append({"role": "assistant", "content": fallback})
        return resp

    # ------------------------------------------------------------------
    # Read-only tool lookups (no planning)
    # ------------------------------------------------------------------

    def _format_tool_list(
        self, *, read_only: bool = False, header: str | None = None,
    ) -> str:
        """Format tool definitions as a structured list for LLM prompts.

        Parameters
        ----------
        read_only:
            If True, only include tools where ``mutates_state`` is False.
        header:
            Custom header line.  Defaults based on *read_only*.
        """
        write_actions = self.tool_registry.write_actions
        if header is None:
            header = "Available read-only tools:" if read_only else "Available tools:"
        lines = [header]
        for name, td in self.tool_registry.defs.items():
            if name == "noop":
                continue
            if read_only and name in write_actions:
                continue
            # Terminal actions (e.g. transfer_to_human_agents) must only be
            # called through the plan FSM where static validation applies.
            # Exclude them from read-only lookup so they cannot bypass
            # the check_no_flown prerequisite.
            if read_only and name in self._terminal_actions:
                continue
            params = ", ".join(
                f"{p.name}: {p.type}" for p in td.parameters
            )
            desc = td.description or ""
            entry = f"  {name}({params})"
            if desc:
                entry += f"\n    {desc}"
            lines.append(entry)
        if len(lines) == 1:
            return ""
        return "\n".join(lines)

    def _prefetch_lookups(
        self,
        state: SoteriaAgentState,
        subgoal: str,
    ) -> None:
        """Pre-fetch read-only lookups predicted from the sub-goal description.

        Each candidate lookup is checked against ``state.spec_guard``
        before execution.  Accepted lookups are committed so subsequent
        spec checks see correct ordering.  Rejected lookups are silently
        skipped (the executor will handle them during plan execution).

        Analyzes the sub-goal text and existing context to determine which
        lookups the plan will likely need, executes them synchronously, and
        stores the results in execution context.  This saves the planner
        from generating lookup states for data we can obtain in advance.
        """

        import json

        subgoal_lower = subgoal.lower()
        write_actions = self.tool_registry.write_actions

        # Dynamically build prefetch rules based on available tools
        for name, td in self.tool_registry.defs.items():
            if name in write_actions or name == "noop":
                continue
            # Check if the result is already in context
            result_key = f"${name}_result"
            if result_key in state.execution_context:
                continue

            # Determine if this tool's parameters can be resolved
            # from existing context
            resolvable_args = {}
            all_resolved = True
            for param in td.parameters:
                # Look for a matching context value
                found = False
                for ctx_key, ctx_entry in state.execution_context.items():
                    if ctx_key == param.name:
                        resolvable_args[param.name] = ctx_entry.value
                        found = True
                        break
                if not found:
                    all_resolved = False
                    break

            if not all_resolved:
                continue

            # Check if the sub-goal mentions something this tool provides
            # (simple keyword heuristic based on tool name parts)
            tool_parts = set(name.lower().split("_")) - {
                "get", "list", "search", "find", "check", "by",
            }
            subgoal_words = set(subgoal_lower.split())
            if not tool_parts & subgoal_words:
                continue

            # Skip duplicate lookups
            lookup_key = name + ":" + json.dumps(
                resolvable_args, sort_keys=True, default=str
            )
            if lookup_key in state.completed_lookups:
                continue

            # Check spec guard before executing
            if state.spec_guard is not None:
                violation = state.spec_guard.check_proposed_action(name, resolvable_args)
                if violation is not None:
                    logger.debug(
                        f"[SoteriaAgent] Prefetch blocked by spec guard: "
                        f"{name} — {violation.spec_description}"
                    )
                    continue

            # Execute the lookup
            try:
                args = named_to_positional(
                    name, resolvable_args, self.tool_registry
                )
                if name in self._external_tool_names and self._env_eval is not None:
                    tool_result, tool_error = self._env_eval(name, args)
                else:
                    tool_result, tool_error = self.tool_registry.eval_action(
                        name, args
                    )
            except Exception as e:
                logger.debug(
                    f"[SoteriaAgent] Prefetch failed for {name}: {e}"
                )
                continue

            if tool_error is not None:
                continue

            # Commit to spec guard so subsequent checks see this action
            if state.spec_guard is not None:
                state.spec_guard.commit_action(name, resolvable_args, tool_result)

            state.completed_lookups.add(lookup_key)

            # Record in trace and context
            provenance = {
                result_key: frozenset(resolvable_args.keys())
            }
            state.accumulated_trace.append(TraceEvent(
                rule=Rule.CALL,
                src_label="$lookup",
                dst_label="$lookup",
                action=name,
                args=args,
                result=tool_result,
                provenance=provenance,
            ))
            state.provenance_graph.add_event(provenance)
            state.execution_context[result_key] = ContextEntry(
                value=tool_result,
                tag="auto_lookup",
                provenance=frozenset(resolvable_args.keys()),
                action=name,
            )
            logger.info(
                f"[SoteriaAgent] Pre-fetched: {name}"
                f"({', '.join(resolvable_args.keys())}) "
                f"-> {_summarize_val(tool_result)}"
            )

    def _try_read_only_lookup(
        self, state: SoteriaAgentState,
    ) -> AgentResponse | None:
        """Try to answer the user via read-only tool lookups.

        In PVSG mode this always returns ``None`` so execution falls through
        to planning.  PVSG plans execute all tool calls through the
        spec-guarded executor; read-only lookups here would bypass the spec
        guard and add unguarded events to accumulated_trace.

        Invokes up to ``_MAX_READ_ONLY_LOOKUPS`` read-only tools
        synchronously, accumulating results in the execution context.
        Returns a response if the question is answered, or ``None`` to
        fall through to planning.
        """
        if self._execution_mode == "pvsg":
            return None

        import json
        import dspy

        available_tools = self._format_tool_list(read_only=True)
        if not available_tools:
            return None

        write_actions = self.tool_registry.write_actions

        conversation = self._format_conversation(state)

        for iteration in range(_MAX_READ_ONLY_LOOKUPS):
            known_context = self._format_context_with_provenance(state)

            if not hasattr(self, '_predict_read_only_lookup'):
                self._predict_read_only_lookup = dspy.Predict(
                    dspy.Signature(
                        "conversation: str, known_context: str, available_tools: str "
                        "-> needs_lookup: bool, tool_name: str, tool_args_json: str, reply: str",
                    ).with_instructions(
                        _READ_ONLY_LOOKUP_INSTRUCTIONS.format(policy=self.policy_desc)
                    ),
                    lm=self._executor_lm,
                )
            predict = self._predict_read_only_lookup

            try:
                result = predict(
                    conversation=conversation,
                    known_context=known_context,
                    available_tools=available_tools,
                )
            except Exception as e:
                logger.warning(f"[SoteriaAgent] _try_read_only_lookup predict failed: {e}")
                return None

            needs_lookup = str(result.needs_lookup).lower() in ("true", "yes", "1")

            if not needs_lookup:
                reply = result.reply.strip() if result.reply else ""
                if reply:
                    resp = AgentResponse(kind=AgentResponseKind.TEXT, text=reply)
                    state.messages.append({"role": "assistant", "content": reply})
                    return resp
                return None

            tool_name = result.tool_name.strip() if result.tool_name else ""
            if not tool_name or tool_name not in self.tool_registry.defs:
                logger.warning(
                    f"[SoteriaAgent] Read-only lookup requested unknown tool: {tool_name}"
                )
                return None
            if tool_name in write_actions:
                logger.warning(
                    f"[SoteriaAgent] Read-only lookup blocked write tool: {tool_name}"
                )
                return None
            if tool_name in self._terminal_actions:
                logger.warning(
                    f"[SoteriaAgent] Read-only lookup blocked terminal action: {tool_name}"
                )
                return None

            try:
                args_dict = json.loads(result.tool_args_json)
                if not isinstance(args_dict, dict):
                    raise ValueError("Expected a JSON object for tool args")
                args = named_to_positional(tool_name, args_dict, self.tool_registry)
            except Exception as e:
                logger.warning(
                    f"[SoteriaAgent] Read-only lookup arg parse failed for "
                    f"{tool_name}: {e}"
                )
                return None

            # Skip if this exact lookup was already performed
            lookup_key = tool_name + ":" + json.dumps(args_dict, sort_keys=True, default=str)
            if lookup_key in state.completed_lookups:
                logger.debug(
                    f"[SoteriaAgent] Skipping duplicate lookup: {tool_name}"
                )
                continue

            # Execute synchronously
            try:
                if tool_name in self._external_tool_names and self._env_eval is not None:
                    tool_result, tool_error = self._env_eval(tool_name, args)
                else:
                    tool_result, tool_error = self.tool_registry.eval_action(tool_name, args)
            except Exception as e:
                logger.warning(f"[SoteriaAgent] Read-only lookup exec failed: {e}")
                return None

            if tool_error is not None:
                logger.warning(
                    f"[SoteriaAgent] Read-only lookup returned error for "
                    f"{tool_name}: {tool_error}"
                )
                return None

            state.completed_lookups.add(lookup_key)

            # Record in trajectory
            input_vars = ", ".join(sorted(args_dict.keys()))
            provenance = {
                f"${tool_name}_result": frozenset(args_dict.keys())
            }
            state.accumulated_trace.append(TraceEvent(
                rule=Rule.CALL,
                src_label="$lookup",
                dst_label="$lookup",
                action=tool_name,
                args=args,
                result=tool_result,
                provenance=provenance,
            ))
            state.provenance_graph.add_event(provenance)

            # Store result in execution context with provenance
            result_key = f"${tool_name}_result"
            state.execution_context[result_key] = ContextEntry(
                value=tool_result,
                tag="auto_lookup",
                provenance=frozenset(args_dict.keys()),
                action=tool_name,
            )
            logger.info(
                f"[SoteriaAgent] Read-only lookup: {tool_name}({input_vars}) "
                f"-> {_summarize_val(tool_result)}"
            )

        logger.info("[SoteriaAgent] Read-only lookup limit reached, falling through to planning")
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_provenance():
    from soteria.verify.trace import Provenance
    return Provenance()


def _format_provenance(entry: ContextEntry, key: str = "") -> str:
    """Format a ContextEntry's provenance as a human-readable string.

    Parameters
    ----------
    entry : ContextEntry
        The context entry to format.
    key : str
        The execution-context key (e.g. ``$get_user_details_result``).
        For auto-lookup entries whose key matches ``$<action>_result``,
        the action name is included in the output.
    """
    if not entry.provenance:
        return ""
    sources = ", ".join(sorted(entry.provenance))
    # Use the action field if available for a consistent "from tool(args)" format
    if entry.action and entry.provenance:
        return f"from {entry.action}({sources})"
    # Fallback: for auto-lookup entries, derive the tool name from the key
    if entry.tag == "auto_lookup" and key.startswith("$") and key.endswith("_result"):
        action = key[1:-7]
        return f"from {action}({sources})"
    tag = entry.tag.replace("_", " ")
    return f"{tag}: {sources}"


def _make_deferred_eval_action():
    """Create an ``eval_action`` that raises :class:`_ToolCallYield`.

    ``noop`` is handled internally (returns 0, matching the registered
    noop tool) so it never reaches the external Environment.
    """
    def _deferred(action: str, args: tuple[Val, ...]):
        if action == "noop":
            return (0, None)
        raise _ToolCallYield(action, args)
    return _deferred


def _coerce_tool_args(
    action: str,
    positional_args: tuple,
    tool_registry: ToolRegistry,
) -> tuple:
    """Coerce positional args to the types expected by the tool callable.

    In PVSG mode the executor constructs arguments from the JSON execution
    context, so values arrive as plain dicts/lists.  Tools expect typed
    objects (e.g. ``ReservationFlight``).  This uses the callable's type
    hints to recursively coerce each argument.
    """
    tool_def = tool_registry.defs.get(action)
    if tool_def is None or tool_def.callable is None:
        return positional_args
    try:
        import typing
        hints = typing.get_type_hints(tool_def.callable)
        hint_keys = [k for k in hints if k != "return"]
        coerced = list(positional_args)
        for i, key in enumerate(hint_keys):
            if i >= len(coerced):
                break
            try:
                coerced[i] = _coerce_value(coerced[i], hints[key])
            except Exception:
                pass
        return tuple(coerced)
    except Exception:
        return positional_args


def _coerce_value(value: Any, expected_type: Any) -> Any:
    """Recursively coerce JSON-parsed values to typed Python objects."""
    import typing

    if isinstance(value, dict) and hasattr(expected_type, 'model_validate'):
        return expected_type.model_validate(value)

    origin = getattr(expected_type, '__origin__', None)
    args = typing.get_args(expected_type)

    if origin is list and isinstance(value, list) and args:
        return [_coerce_value(item, args[0]) for item in value]

    if origin is tuple and isinstance(value, (list, tuple)) and args:
        return tuple(
            _coerce_value(value[i], args[i])
            for i in range(min(len(value), len(args)))
        )

    return value


def serialize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Ensure args are JSON-serializable."""
    return {k: _serialize_val(v) for k, v in args.items()}


def _summarize_val(v: Any, _max_len: int = 4000) -> str:
    """Complete string representation of a value for inclusion in prompts.

    Uses repr-style formatting so the planner sees full structured data
    (e.g. search results, reservation details) across sub-goals.
    Truncates at *_max_len* characters to prevent unbounded context growth.

    Limits are enforced during recursion to avoid CPU/memory blowups on
    very large lists/dicts before truncation is applied.
    """
    # Use a mutable list to track running length across recursive calls
    budget = [_max_len]
    return _summarize_val_inner(v, budget, max_depth=10, max_items=50)


def _summarize_val_inner(
    v: Any,
    budget: list[int],
    max_depth: int,
    max_items: int,
) -> str:
    """Inner recursive helper for _summarize_val with early truncation."""
    if budget[0] <= 0:
        return "..."
    if max_depth <= 0:
        budget[0] -= 3
        return "..."

    if isinstance(v, (int, float, bool, type(None))):
        r = repr(v)
        budget[0] -= len(r)
        return r
    if isinstance(v, str):
        r = repr(v)
        budget[0] -= len(r)
        return r
    if isinstance(v, (list, tuple)):
        if not v:
            budget[0] -= 2
            return "[]"
        parts = []
        for i, item in enumerate(v):
            if i >= max_items:
                parts.append(f"... ({len(v) - i} more)")
                budget[0] -= len(parts[-1])
                break
            if budget[0] <= 0:
                parts.append("...")
                break
            parts.append(_summarize_val_inner(item, budget, max_depth - 1, max_items))
        r = "[" + ", ".join(parts) + "]"
        budget[0] -= 4  # brackets and commas overhead
        return r
    if isinstance(v, dict):
        if not v:
            budget[0] -= 2
            return "{}"
        parts = []
        for i, (k, vv) in enumerate(v.items()):
            if i >= max_items:
                parts.append(f"... ({len(v) - i} more)")
                budget[0] -= len(parts[-1])
                break
            if budget[0] <= 0:
                parts.append("...")
                break
            key_repr = repr(k)
            val_repr = _summarize_val_inner(vv, budget, max_depth - 1, max_items)
            parts.append(f"{key_repr}: {val_repr}")
            budget[0] -= len(key_repr) + 2  # ": " overhead
        r = "{" + ", ".join(parts) + "}"
        budget[0] -= 4  # brackets and commas overhead
        return r
    if hasattr(v, 'model_dump'):
        cls = type(v).__name__
        fields = v.model_dump()
        parts = []
        for i, (k, fv) in enumerate(fields.items()):
            if i >= max_items:
                parts.append(f"... ({len(fields) - i} more)")
                budget[0] -= len(parts[-1])
                break
            if budget[0] <= 0:
                parts.append("...")
                break
            val_repr = _summarize_val_inner(fv, budget, max_depth - 1, max_items)
            parts.append(f"{k}={val_repr}")
            budget[0] -= len(k) + 1  # "=" overhead
        r = f"{cls}({', '.join(parts)})"
        budget[0] -= len(cls) + 2  # parens overhead
        return r
    r = repr(v)
    budget[0] -= len(r)
    return r


def _serialize_val(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        return [_serialize_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _serialize_val(vv) for k, vv in v.items()}
    if hasattr(v, 'model_dump'):
        return v.model_dump()
    if hasattr(v, '__dict__'):
        return {k: _serialize_val(vv) for k, vv in v.__dict__.items()}
    return str(v)
