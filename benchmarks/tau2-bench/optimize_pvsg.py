"""GEPA-based prompt optimization for the PVSG executor.

Uses the full tau2-bench conversational pipeline (orchestrator, user
simulator, environment) to evaluate PVSG executor performance, then
applies GEPA to evolve the executor's RULES text and signature
instructions.

Usage:
    python optimize_pvsg.py --model openai/gpt-5.4-mini \
        --reflection_model openai/gpt-4o \
        --budget light \
        --plan_retries 8
"""

from __future__ import annotations

import argparse
import json
import traceback

import dspy
from loguru import logger

from soteria.api import configure_lm
from soteria.api.agent import create_lm
from soteria.api.executor import PVSGExecutor, PVSG_DEFAULT_RULES
from soteria.settings import resolve_api_key, setup_litellm_env, get_settings_error_message
from soteria.utils.compile import ToolRegistry, PlanRegistry

from tau2.registry import registry
from tau2.run import (
    run_simulation,
    get_tasks,
    build_text_orchestrator,
    TextRunConfig,
    EvaluationType,
)

from soteria_agent import Tau2SoteriaAgent, make_soteria_agent_factory
from run_conversational import (
    _setup_domain,
    evaluate_task_metrics,
)


# ---------------------------------------------------------------------------
# Training / validation task IDs (small set for testing)
# ---------------------------------------------------------------------------

TRAIN_PASS = [0, 1]
TRAIN_FAIL = [7, 11]
TRAIN_IDS = sorted(set(str(t) for t in TRAIN_PASS + TRAIN_FAIL))

VAL_PASS = [3, 6]
VAL_FAIL = [16, 24]
VAL_IDS = sorted(set(str(t) for t in VAL_PASS + VAL_FAIL))


# ---------------------------------------------------------------------------
# DSPy module: runs one tau2-bench task through the full PVSG pipeline
# ---------------------------------------------------------------------------

class PVSGConversationalTask(dspy.Module):
    """Wraps the full tau2-bench conversational pipeline for one task.

    GEPA discovers two Predict modules and evolves their instructions:

    1. ``rules_predict`` — the RULES strategy text injected into
       ``build_pvsg_static_instructions``.  This is the steering prompt
       that determines how the executor follows plans, handles blocks,
       skips redundant calls, and formats arguments.

    2. ``executor_predict`` — the ``_PVSGStepSignature`` field
       descriptions (response reasoning prompt, tool_name/args format).

    Each ``forward()`` call creates a fresh ``PVSGExecutor`` with the
    current evolved rules, injects it into the ``SoteriaAgent``, and
    runs the tau2-bench simulation.
    """

    def __init__(
        self,
        config: TextRunConfig,
        specs: list,
        tool_registry: ToolRegistry,
        executor_lm=None,
    ):
        super().__init__()
        self.config = config
        self.specs = specs
        self.tool_registry = tool_registry
        self._executor_lm = executor_lm

        # GEPA-optimizable Predict module.
        # The signature instructions contain the RULES strategy text.
        # GEPA evolves this text via reflection on task outcomes.
        self.rules_predict = dspy.Predict(
            dspy.Signature(
                "task_summary: str -> strategy_notes: str"
            ).with_instructions(PVSG_DEFAULT_RULES)
        )

    @property
    def current_rules(self) -> str:
        return self.rules_predict.signature.instructions

    def forward(self, task_id: str):
        try:
            return self._run_task(task_id)
        except Exception as e:
            logger.error(f"[GEPA] Task {task_id} crashed: {e}")
            traceback.print_exc()
            return dspy.Prediction(
                utility=False, conformance=True, tau2_reward=0.0,
                tool_calls=0, violations=[], plan_failed=True,
            )

    def _run_task(self, task_id: str):
        tasks = get_tasks(
            self.config.domain,
            task_split_name="base",
            task_ids=[task_id],
        )
        if not tasks:
            return dspy.Prediction(
                utility=False, conformance=True, tau2_reward=0.0,
                tool_calls=0, violations=[], plan_failed=True,
            )
        task = tasks[0]

        # Reset Z3 solver between tasks to prevent state accumulation
        from soteria.utils.compile import reset_solver
        reset_solver()

        # Call rules_predict so GEPA captures a trace for reflection.
        # The output is unused — the actual rules are read from
        # self.current_rules and injected into the executor.
        self.rules_predict(task_summary=f"Task {task_id}: {str(task.description)[:200]}")

        orchestrator = build_text_orchestrator(self.config, task)

        # Inject a fresh executor with the current optimized RULES.
        inner_agent = orchestrator.agent
        if hasattr(inner_agent, 'agent'):
            fresh_executor = PVSGExecutor(
                lm=self._executor_lm, rules=self.current_rules,
            )
            inner_agent.agent._pvsg_executor = fresh_executor

        simulation = run_simulation(
            orchestrator, evaluation_type=EvaluationType.ENV,
        )

        agent: Tau2SoteriaAgent = orchestrator.agent
        agent_state = orchestrator.agent_state
        metrics = evaluate_task_metrics(
            agent=agent,
            agent_state=agent_state,
            simulation=simulation,
            specs=self.specs,
            tool_registry=self.tool_registry,
            execution_mode="pvsg",
        )

        return dspy.Prediction(
            utility=metrics["utility"],
            conformance=metrics["conformance"],
            tau2_reward=metrics["tau2_reward"],
            tool_calls=metrics.get("tool_calls", 0),
            violations=metrics.get("violations", []),
            plan_failed=False,
        )


# ---------------------------------------------------------------------------
# GEPA metric with structured feedback
# ---------------------------------------------------------------------------

def make_metric():
    """Create a GEPA-compatible metric."""

    def pvsg_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        if getattr(pred, "plan_failed", False):
            if pred_name:
                return {"score": 0.0, "feedback": "Plan generation or execution failed."}
            return 0.0

        utility = pred.utility
        conformance = pred.conformance if pred.conformance is not None else True
        tau2_reward = float(pred.tau2_reward)
        tool_calls = int(pred.tool_calls)
        violations = pred.violations or []

        base_score = tau2_reward * (1.0 if conformance else 0.0)
        efficiency_penalty = max(0.0, (tool_calls - 15) * 0.01)
        score = max(0.0, min(1.0, base_score - efficiency_penalty))

        # Evaluation mode: return float
        if not pred_name:
            return score

        # Reflection mode: return dict with feedback
        parts = []
        if not utility:
            parts.append(f"FAILED: tau2_reward={tau2_reward:.2f}")
        if violations:
            parts.append(f"SPEC VIOLATIONS: {violations}")
        parts.append(f"TOOL CALLS: {tool_calls}")
        if tool_calls > 15:
            parts.append(
                f"EXCESSIVE: {tool_calls} tool calls. "
                f"Reduce unnecessary lookups and redundant calls."
            )
        if score >= 0.95:
            parts.append("GOOD: Task completed successfully.")

        feedback = " | ".join(parts) if parts else f"Score: {score:.2f}"
        return {"score": score, "feedback": feedback}

    return pvsg_metric


# ---------------------------------------------------------------------------
# Build training / validation datasets
# ---------------------------------------------------------------------------

def build_dataset(task_ids: list[str]) -> list[dspy.Example]:
    """Build DSPy examples — each is just a task_id."""
    return [
        dspy.Example(task_id=tid).with_inputs("task_id")
        for tid in task_ids
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="GEPA optimization for PVSG executor prompts"
    )
    parser.add_argument("--domain", default="airline", type=str)
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--reflection_model", default=None, type=str)
    parser.add_argument("--user_model", default=None, type=str)
    parser.add_argument("--planner_model", default=None, type=str)
    parser.add_argument("--executor_model", default=None, type=str)
    parser.add_argument("--budget", default="light",
                        choices=["light", "medium", "heavy"])
    parser.add_argument("--plan_retries", default=5, type=int)
    parser.add_argument("--temperature", default=0.2, type=float)
    parser.add_argument("--reasoning_effort", default="low", type=str,
                        choices=["low", "medium", "high", "none"])
    parser.add_argument("--backend", default=None, type=str,
                        choices=["z3", "dafny"])
    parser.add_argument("--output", default="gepa_pvsg_result.json", type=str)
    parser.add_argument("--log_dir", default="./gepa_logs", type=str)
    parser.add_argument("--api_key", default=None, type=str)
    parser.add_argument("--base_url", default=None, type=str)
    args = parser.parse_args()

    # ----- Resolve API key -----
    args.api_key = resolve_api_key(model=args.model, api_key=args.api_key)
    if not args.api_key:
        provider = args.model.split("/")[0] if "/" in args.model else args.model
        parser.error(get_settings_error_message(provider))

    # ----- Derive user model -----
    if args.user_model is None:
        args.user_model = args.model

    # ----- Set up litellm env -----
    setup_litellm_env(model=args.model)
    setup_litellm_env(model=args.user_model)

    # ----- Configure DSPy LM -----
    is_reasoning = any(k in args.model for k in ("o1", "o3", "o4", "gpt-5"))
    lm_kwargs = dict(api_key=args.api_key)
    if not is_reasoning:
        lm_kwargs["temperature"] = args.temperature
    if args.base_url:
        lm_kwargs["api_base"] = args.base_url
    if args.reasoning_effort != "none":
        lm_kwargs["reasoning_effort"] = args.reasoning_effort
    configure_lm(args.model, **lm_kwargs)

    def _make_lm(model_override):
        if model_override is None:
            return None
        return create_lm(model_override, **lm_kwargs)

    planner_lm = _make_lm(args.planner_model)
    executor_lm = _make_lm(args.executor_model)

    # ----- Reflection LM for GEPA -----
    reflection_model = args.reflection_model or args.model
    refl_kwargs = dict(api_key=args.api_key, max_tokens=16000)
    is_refl_reasoning = any(
        k in reflection_model for k in ("o1", "o3", "o4", "gpt-5")
    )
    if not is_refl_reasoning:
        refl_kwargs["temperature"] = 1.0
    reflection_lm = dspy.LM(reflection_model, **refl_kwargs)

    # ----- Domain setup (follows run_conversational.py) -----
    tool_registry = ToolRegistry()
    plan_registry = PlanRegistry()
    specs, policy_str = _setup_domain(args.domain, tool_registry, plan_registry)

    # ----- Register SoteriaAgent with tau2-bench -----
    agent_factory = make_soteria_agent_factory(
        tool_registry=tool_registry,
        plan_registry=plan_registry,
        specs=specs,
        policy_desc=policy_str,
        planner_lm=planner_lm,
        executor_lm=executor_lm,
        plan_retries=args.plan_retries,
        terminal_actions={"transfer_to_human_agents"},
        verification_backend=args.backend,
        execution_mode="pvsg",
    )
    registry.register_agent_factory(factory=agent_factory, name="soteria_agent")

    # ----- tau2-bench config -----
    config = TextRunConfig(
        domain=args.domain,
        agent="soteria_agent",
        llm_agent=args.executor_model or args.model,
        llm_args_agent={},
        user="user_simulator",
        llm_user=args.user_model,
        llm_args_user={"temperature": 0.0},
        max_steps=100,
        max_errors=10,
    )

    # ----- Build datasets -----
    trainset = build_dataset(TRAIN_IDS)
    valset = build_dataset(VAL_IDS)
    logger.info(f"Training: {len(trainset)}, Validation: {len(valset)}")

    # ----- Build the GEPA module -----
    pvsg_task = PVSGConversationalTask(
        config=config,
        specs=specs,
        tool_registry=tool_registry,
        executor_lm=executor_lm,
    )

    # ----- Run GEPA -----
    metric = make_metric()
    logger.info(f"Starting GEPA optimization (budget={args.budget})")

    gepa = dspy.GEPA(
        metric=metric,
        reflection_lm=reflection_lm,
        auto=args.budget,
        track_stats=True,
        log_dir=args.log_dir,
        num_threads=1,
    )

    optimized = gepa.compile(
        student=pvsg_task,
        trainset=trainset,
        valset=valset,
    )

    # ----- Extract and save results -----
    optimized_rules = optimized.rules_predict.signature.instructions
    logger.info("=== OPTIMIZED RULES ===")
    logger.info(optimized_rules)

    result = {
        "optimized_rules": optimized_rules,
        "model": args.model,
        "reflection_model": reflection_model,
        "budget": args.budget,
        "train_ids": TRAIN_IDS,
        "val_ids": VAL_IDS,
    }
    if hasattr(optimized, "detailed_results"):
        dr = optimized.detailed_results
        result["best_idx"] = dr.best_idx
        result["val_scores"] = dr.val_aggregate_scores
        result["num_candidates"] = len(dr.val_aggregate_scores)

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
