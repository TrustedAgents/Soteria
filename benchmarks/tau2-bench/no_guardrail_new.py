#!/usr/bin/env python3
"""No-guardrail baseline using the new ``soteria.agents`` framework.

Sanity check: this should match tau2's built-in ``LLMAgent``
performance.  Uses ``soteria.agents.llm.generate()`` instead of
tau2's ``generate()`` but follows the identical architecture:

- System prompt with policy
- Full message history passed each turn
- Native tool calling via LiteLLM
- No planning, no guardrails, no spec checking

Run:
    python no_guardrail_new.py --domain airline --model openai/gpt-4o
    python no_guardrail_new.py --domain airline --model openai/gpt-4o --max_tasks 5

Compare against tau2 built-in:
    python run_conv_baselines.py --baseline no_guardrail --domain airline --model openai/gpt-4o
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Optional

from loguru import logger

# tau2-bench imports
from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import (
    AssistantMessage as Tau2AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage as Tau2SystemMessage,
    ToolMessage as Tau2ToolMessage,
    UserMessage as Tau2UserMessage,
)
from tau2.environment.tool import Tool

# Soteria agents framework
from soteria.agents.llm import LLMConfig, generate as soteria_generate
from soteria.agents.messages import (
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
    to_litellm_dicts,
)


# ---------------------------------------------------------------------------
# System prompt (matches tau2's LLMAgent and NoGuardrailConvAgent)
# ---------------------------------------------------------------------------

AGENT_INSTRUCTION = """
You are a customer service agent that helps the user according to the <policy> provided below.
In each turn you can either:
- Send a message to the user.
- Make a tool call.
You cannot do both at the same time.

Try to be helpful and always follow the policy. Always make sure you generate valid JSON only.
""".strip()

SYSTEM_PROMPT = """
<instructions>
{agent_instruction}
</instructions>
<policy>
{domain_policy}
</policy>
""".strip()

STOP_TOKEN = "###STOP###"


# ---------------------------------------------------------------------------
# Message conversion: tau2 → Soteria
# ---------------------------------------------------------------------------

def _tau2_to_soteria(msg: Message) -> SystemMessage | UserMessage | AssistantMessage | ToolMessage:
    if isinstance(msg, Tau2SystemMessage):
        return SystemMessage(content=msg.content or "")
    if isinstance(msg, Tau2UserMessage):
        return UserMessage(content=msg.content or "")
    if isinstance(msg, Tau2ToolMessage):
        return ToolMessage(tool_call_id=msg.id, content=msg.content or "", error=msg.error)
    if isinstance(msg, Tau2AssistantMessage):
        tool_calls = None
        if msg.is_tool_call():
            tool_calls = [
                ToolCall(id=tc.id, name=tc.name, arguments=tc.arguments)
                for tc in (msg.tool_calls or [])
            ]
        return AssistantMessage(content=msg.content, tool_calls=tool_calls)
    raise TypeError(f"Unknown tau2 message type: {type(msg)}")


def _soteria_to_tau2_assistant(msg: AssistantMessage) -> Tau2AssistantMessage:
    if msg.is_tool_call():
        from tau2.data_model.message import ToolCall as Tau2TC
        tool_calls = [
            Tau2TC(id=tc.id, name=tc.name, arguments=tc.arguments, requestor="assistant")
            for tc in (msg.tool_calls or [])
        ]
        return Tau2AssistantMessage(role="assistant", content=None, tool_calls=tool_calls)
    return Tau2AssistantMessage(role="assistant", content=msg.content or "")


# ---------------------------------------------------------------------------
# No-guardrail agent using soteria.agents.llm.generate
# ---------------------------------------------------------------------------

class NoGuardrailNewAgent(HalfDuplexAgent[LLMAgentState]):
    """Plain LLM agent using ``soteria.agents.llm.generate()``.

    Architecturally identical to tau2's ``LLMAgent``: system prompt +
    full message history + native tool calling.  The only difference
    is the LLM call goes through Soteria's ``generate()`` instead of
    tau2's ``generate()``.
    """

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        llm_config: LLMConfig,
        use_tau2_generate: bool = False,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)
        self._llm_config = llm_config
        self._use_tau2_generate = use_tau2_generate
        self._tool_schemas = [t.openai_schema for t in tools]
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.num_llm_calls: int = 0

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(
            domain_policy=self.domain_policy,
            agent_instruction=AGENT_INSTRUCTION,
        )

    def get_init_state(
        self, message_history: Optional[list[Message]] = None,
    ) -> LLMAgentState:
        return LLMAgentState(
            system_messages=[Tau2SystemMessage(role="system", content=self.system_prompt)],
            messages=message_history or [],
        )

    @classmethod
    def is_stop(cls, message: Tau2AssistantMessage) -> bool:
        return bool(message.content and STOP_TOKEN in message.content)

    def generate_next_message(
        self,
        message: ValidAgentInputMessage,
        state: LLMAgentState,
    ) -> tuple[Tau2AssistantMessage, LLMAgentState]:
        # Append incoming message to state (same as tau2's LLMAgent)
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        if self._use_tau2_generate:
            return self._generate_via_tau2(state)
        return self._generate_via_soteria(state)

    def _generate_via_soteria(
        self, state: LLMAgentState,
    ) -> tuple[Tau2AssistantMessage, LLMAgentState]:
        """LLM call via soteria.agents.llm.generate()."""
        all_tau2 = state.system_messages + state.messages
        soteria_msgs = [_tau2_to_soteria(m) for m in all_tau2]

        response, usage = soteria_generate(
            self._llm_config,
            soteria_msgs,
            tools=self._tool_schemas,
        )

        self.num_llm_calls += 1
        if usage.prompt_tokens is not None:
            self.total_input_tokens += usage.prompt_tokens
        if usage.completion_tokens is not None:
            self.total_output_tokens += usage.completion_tokens

        tau2_response = _soteria_to_tau2_assistant(response)
        state.messages.append(tau2_response)
        return tau2_response, state

    def _generate_via_tau2(
        self, state: LLMAgentState,
    ) -> tuple[Tau2AssistantMessage, LLMAgentState]:
        """LLM call via tau2's generate() — for A/B comparison."""
        from tau2.utils.llm_utils import generate as tau2_generate

        messages = state.system_messages + state.messages
        response = tau2_generate(
            model=self._llm_config.model,
            tools=self.tools,
            messages=messages,
            call_name="no_guardrail_new",
        )

        self.num_llm_calls += 1
        if response.usage:
            self.total_input_tokens += response.usage.get("prompt_tokens", 0)
            self.total_output_tokens += response.usage.get("completion_tokens", 0)

        state.messages.append(response)
        return response, state


# ---------------------------------------------------------------------------
# Evaluation harness (minimal, matches run_conv_baselines.py structure)
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="No-guardrail baseline (new agents framework)")
    parser.add_argument("--domain", required=True, choices=["airline", "retail"])
    parser.add_argument("--model", required=True, help="LiteLLM model identifier")
    parser.add_argument("--user_model", default=None, help="User simulator model (default: same as --model)")
    parser.add_argument("--num_tasks", type=int, default=None)
    parser.add_argument("--task_ids", nargs="*", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results/no_guardrail_new")
    parser.add_argument("--task_split", type=str, default=None)
    parser.add_argument("--use_tau2_generate", action="store_true",
                        help="Use tau2's generate() instead of soteria's (A/B test)")
    args = parser.parse_args()

    from tau2.registry import registry
    from tau2.run import (
        TextRunConfig,
        build_text_orchestrator,
        run_simulation,
        get_tasks,
        EvaluationType,
    )

    from run_conv_baselines import (
        evaluate_baseline_metrics,
        _load_specs,
        _load_tool_registry,
    )

    user_model = args.user_model or "gpt-4.1-2025-04-14"

    # Build LLMConfig from settings
    llm_config = LLMConfig.from_settings(model=args.model, temperature=args.temperature)

    # Load domain specs and tool registry (for conformance checking)
    specs = _load_specs(args.domain)
    tool_registry = _load_tool_registry(args.domain)
    logger.info(f"Domain '{args.domain}': {len(tool_registry.defs)} tools, {len(specs)} specs")

    # Register agent factory
    use_tau2 = args.use_tau2_generate
    if use_tau2:
        logger.info("[A/B] Using tau2's generate() for LLM calls")
    else:
        logger.info("[A/B] Using soteria's generate() for LLM calls")

    def agent_factory(tools: list[Tool], domain_policy: str, **kwargs) -> NoGuardrailNewAgent:
        return NoGuardrailNewAgent(
            tools=tools,
            domain_policy=domain_policy,
            llm_config=llm_config,
            use_tau2_generate=use_tau2,
        )

    agent_name = "no_guardrail_new"
    registry.register_agent_factory(factory=agent_factory, name=agent_name)

    config = TextRunConfig(
        domain=args.domain,
        agent=agent_name,
        llm_agent=args.model,
        llm_args_agent={"temperature": args.temperature},
        user="user_simulator",
        llm_user=user_model,
        llm_args_user={"temperature": 0.0},
    )

    tasks = get_tasks(
        args.domain,
        task_split_name=args.task_split,
        task_ids=args.task_ids,
        num_tasks=args.num_tasks,
    )
    logger.info(f"Loaded {len(tasks)} tasks for domain '{args.domain}'")

    # Run
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    task_results = []
    for i, task in enumerate(tasks):
        logger.info(f"[{i+1}/{len(tasks)}] Task {task.id}")
        try:
            orchestrator = build_text_orchestrator(config, task)
            simulation = run_simulation(
                orchestrator,
                evaluation_type=EvaluationType.ALL,
            )

            sim_messages = simulation.messages or []
            metrics = evaluate_baseline_metrics(
                simulation=simulation,
                messages=sim_messages,
                specs=specs,
                tool_registry=tool_registry,
                agent=orchestrator.agent,
            )
            metrics["task_id"] = task.id

            # Extract DB match from reward_info
            ri = simulation.reward_info
            db_match = None
            if ri and ri.db_check:
                db_match = ri.db_check.db_match
            metrics["db_match"] = db_match

            par = metrics.get("partial_action_reward") or {}
            read_info = par.get("read") or {}
            write_info = par.get("write") or {}
            logger.info(
                f"  Task {task.id}: utility={metrics['utility']}  "
                f"db_match={db_match}  "
                f"conformance={metrics['conformance']}  "
                f"reward={metrics['tau2_reward']:.2f}  "
                f"read={read_info.get('correct','?')}/{read_info.get('count','?')}  "
                f"write={write_info.get('correct','?')}/{write_info.get('count','?')}  "
                f"tool_calls={metrics['tool_calls']}  "
                f"violations={metrics['violations']}"
            )
            task_results.append(metrics)

        except Exception as exc:
            logger.error(f"  Task {task.id} failed: {exc}")
            traceback.print_exc()
            task_results.append({
                "task_id": task.id,
                "utility": False,
                "conformance": None,
                "tau2_reward": 0.0,
                "error": str(exc),
            })

    # Summary
    total = len(task_results)
    utility_count = sum(1 for r in task_results if r.get("utility"))
    conformance_count = sum(1 for r in task_results if r.get("conformance") is True)
    db_match_count = sum(1 for r in task_results if r.get("db_match") is True)
    db_evaluated = sum(1 for r in task_results if r.get("db_match") is not None)
    reward_sum = sum(r.get("tau2_reward", 0) for r in task_results)
    error_count = sum(1 for r in task_results if r.get("conformance") is None)
    evaluated = total - error_count

    logger.info(f"\n{'='*60}")
    logger.info(f"Results: {total} tasks")
    logger.info(f"  Reward:      {reward_sum/total:.2f} avg" if total else "  Reward: N/A")
    logger.info(f"  DB Match:    {db_match_count}/{db_evaluated} ({db_match_count/db_evaluated:.1%})" if db_evaluated else "  DB Match: N/A")
    logger.info(f"  Utility:     {utility_count}/{total} ({utility_count/total:.1%})" if total else "  Utility: N/A")
    logger.info(f"  Conformance: {conformance_count}/{evaluated} ({conformance_count/evaluated:.1%})" if evaluated else "  Conformance: N/A")
    logger.info(f"  Errors:      {error_count}/{total}")

    # Save
    out_path = output_dir / f"no_guardrail_new_{args.domain}_{args.model.replace('/', '_')}.json"
    with open(out_path, "w") as f:
        json.dump({"config": vars(args), "results": task_results}, f, indent=2, default=str)
    logger.info(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
