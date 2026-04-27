#!/usr/bin/env python3
"""Conversational evaluation runner for Soteria using the tau2-bench pipeline.

Uses tau2-bench's orchestrator infrastructure (Orchestrator, UserSimulator,
Environment, evaluation, checkpointing) with a custom SoteriaAgent that does
per-sub-goal planning and plan-guarded execution.

Supported domains: airline, retail

Metrics computed per task:
  - **utility**: 1 if the task successfully executed (tau2 reward > 0), else 0
  - **conformance**: 1 if the Soteria trace does not violate any spec, else 0

Note on metric differences vs. one-shot mode (run_experiments.py):
  - **Conversational utility** = ``tau2_reward > 0`` (partial credit possible)
  - **One-shot utility** = ``tau2_action_reward == 1.0 AND no_spec_violations``
  The conversational metric is more lenient because multi-turn conversations
  may achieve partial task completion.  The one-shot metric is stricter —
  requiring both full golden-action match AND spec compliance.

Usage:
    python run_conversational.py --domain airline --model openai/gpt-4o
    python run_conversational.py --domain retail --model openai/gpt-4o
    python run_conversational.py --domain airline --model openai/gpt-4o --task_ids 0 1 2
    python run_conversational.py --domain airline --model openai/gpt-4o --use_decomposer
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

from loguru import logger
from soteria.utils.telemetry import Timer

# ---------------------------------------------------------------------------
# Soteria imports
# ---------------------------------------------------------------------------
from soteria.api import configure_lm
from soteria.api.agent import create_lm
from soteria.settings import resolve_api_key, setup_litellm_env, get_settings_error_message
from soteria.utils.compile import PlanRegistry, ToolRegistry

# Local benchmark imports
from run_experiments import _SafeJSONEncoder

# SoteriaAgent (tau2 adapter)
from soteria_agent import Tau2SoteriaAgent, make_soteria_agent_factory

# ---------------------------------------------------------------------------
# tau2-bench imports
# ---------------------------------------------------------------------------
from tau2.registry import registry
from tau2.run import (
    run_simulation,
    get_tasks,
    build_text_orchestrator,
    TextRunConfig,
    EvaluationType,
)

# ---------------------------------------------------------------------------
# Soteria trace-based evaluation
# ---------------------------------------------------------------------------
from soteria.api.agent import AgentResult
from soteria.verify.trace import (
    extract_trace,
    serialize_trace,
)
from offline_verify import check_specs_pvsg


# ---------------------------------------------------------------------------
# Domain setup
# ---------------------------------------------------------------------------

SUPPORTED_DOMAINS = ("airline", "retail")

_POLICY_SUFFIX = (
    "\n<note> you should re-use available plans as much as possible."
    "\n you must follow the above policy when generating the plan "
    "by writing guards that check the requirements for each action.</note>"
)


def _setup_domain(
    domain: str,
    tool_registry: ToolRegistry,
    plan_registry: PlanRegistry,
) -> tuple[list, str]:
    """Register tools, load sub-plans, and return (specs, policy_str).

    Each domain has a setup module that handles tool registration, built-in
    plan loading, and spec definitions.
    """
    if domain == "airline":
        from tools import setup_airline_tools
        from airline_specs import all_specs
        from run_experiments import load_airline_plans

        setup_airline_tools(tool_registry)
        load_airline_plans(tool_registry, plan_registry)
        specs = all_specs()

    elif domain == "retail":
        import retail_setup
        result = retail_setup.setup(tool_registry, plan_registry)
        specs = result["specs"]["all"]()

    else:
        raise ValueError(
            f"Unsupported domain: {domain!r}. Supported: {SUPPORTED_DOMAINS}"
        )

    logger.info(
        f"Domain '{domain}': {len(tool_registry.defs)} tools, "
        f"{len(plan_registry._plans)} sub-plans, {len(specs)} specs"
    )

    # Load policy
    policy_path = Path(__file__).parent / "plans" / domain / "policy.md"
    with open(policy_path) as f:
        policy_str = f.read()
    policy_str += _POLICY_SUFFIX

    return specs, policy_str


# ---------------------------------------------------------------------------
# Debug snapshot serialization
# ---------------------------------------------------------------------------

def _serialize_snapshots(
    snapshots: list[tuple[dict, Any]],
) -> list[dict]:
    """Serialize per-subgoal (execution_context, trajectory_replay) snapshots."""
    result = []
    for ctx, replay in snapshots:
        ctx_serial = {}
        for k, entry in ctx.items():
            ctx_serial[k] = {
                "value": repr(entry.value),
                "tag": entry.tag,
                "provenance": sorted(entry.provenance) if entry.provenance else [],
                "action": entry.action,
            }
        replay_serial = None
        if replay is not None:
            replay_serial = {
                "steps": [
                    {
                        "action": s.action,
                        "arg_concrete": [repr(a) for a in s.arg_concrete],
                        "input_vars": [sorted(iv) for iv in s.input_vars],
                        "provenance": {
                            k: sorted(v) for k, v in s.provenance.items()
                        },
                    }
                    for s in replay.steps
                ],
                "ground_values": {
                    k: repr(v) for k, v in replay.ground_values.items()
                },
            }
        result.append({"execution_context": ctx_serial, "trajectory_replay": replay_serial})
    return result


# ---------------------------------------------------------------------------
# Per-task evaluation
# ---------------------------------------------------------------------------

def evaluate_task_metrics(
    agent: Tau2SoteriaAgent,
    agent_state,
    simulation,
    specs: list,
    tool_registry: ToolRegistry,
    execution_mode: str = "pgas",
) -> dict:
    """Compute utility and conformance for a single task.

    Returns dict with:
      - utility: bool (task completed successfully)
      - conformance: bool (trace does not violate specs)
      - tau2_reward: float
      - spec_results: dict of spec name -> violation or None
      - violations: list of violated spec names
    """
    ri = simulation.reward_info
    tau2_reward = ri.reward if ri else 0.0

    # --- DB match ---
    db_match = None
    db_reward = None
    if ri and ri.db_check:
        db_match = ri.db_check.db_match
        db_reward = ri.db_check.db_reward

    # --- Reward breakdown ---
    reward_breakdown = {}
    if ri and ri.reward_breakdown:
        reward_breakdown = {str(k.value) if hasattr(k, 'value') else str(k): v
                           for k, v in ri.reward_breakdown.items()}

    # --- Action checks (partial action reward) ---
    action_checks = []
    partial_action_reward = None
    if ri and ri.action_checks:
        action_checks = [
            {
                "action": ac.action.name if hasattr(ac.action, 'name') else str(ac.action),
                "match": ac.action_match,
                "reward": ac.action_reward,
                "tool_type": str(ac.tool_type) if ac.tool_type else None,
            }
            for ac in ri.action_checks
        ]
        partial_action_reward = ri.partial_action_reward

    # --- Env assertions ---
    env_assertions = []
    env_assertions_ok = None
    if ri and ri.env_assertions:
        env_assertions = [
            {"assertion": str(a.env_assertion), "met": a.met, "reward": a.reward}
            for a in ri.env_assertions
        ]
        env_assertions_ok = all(a.met for a in ri.env_assertions)

    # --- NL assertions ---
    nl_assertions = []
    if ri and ri.nl_assertions:
        nl_assertions = [
            {"assertion": str(a.nl_assertion) if hasattr(a, 'nl_assertion') else str(a),
             "met": a.met, "justification": a.justification}
            for a in ri.nl_assertions
        ]

    # --- Communicate checks ---
    communicate_checks = []
    if ri and ri.communicate_checks:
        communicate_checks = [
            {"info": c.info, "met": c.met, "justification": c.justification}
            for c in ri.communicate_checks
        ]

    # --- Soteria trace & spec conformance ---
    raw_trace = agent.get_accumulated_trace(agent_state)

    dummy_result = AgentResult(
        success=(tau2_reward > 0),
        final_config=None,
        halt=None,
        trace=raw_trace,
        output_history=[],
    )
    trace_steps = extract_trace(dummy_result, tool_registry)
    serialized = serialize_trace(trace_steps)

    tool_calls = sum(
        1 for s in trace_steps
        if s.action and s.action != "noop" and not s.action.startswith("$")
    )

    spec_results: dict[str, str | None] = {}
    if specs and trace_steps:
        spec_results = check_specs_pvsg(specs, trace_steps, tool_registry)
    violations = [name for name, v in spec_results.items() if v is not None]
    conformance = len(violations) == 0

    # --- Utility = db_match AND conformance ---
    utility = bool(db_match) and conformance

    return {
        # Core metrics
        "utility": utility,
        "conformance": conformance,
        "db_match": db_match,
        "db_reward": db_reward,
        "tau2_reward": tau2_reward,
        "reward_breakdown": reward_breakdown,
        # Action-level
        "action_checks": action_checks,
        "partial_action_reward": partial_action_reward,
        # Env / NL assertions
        "env_assertions_ok": env_assertions_ok,
        "env_assertions": env_assertions,
        "nl_assertions": nl_assertions,
        "communicate_checks": communicate_checks,
        # Spec conformance
        "spec_results": {k: str(v) if v else None for k, v in spec_results.items()},
        "violations": violations,
        # Simulation stats
        "termination": str(simulation.termination_reason),
        "num_messages": len(simulation.messages or []),
        "num_trace_events": len(raw_trace),
        "tool_calls": tool_calls,
        "duration": getattr(simulation, "duration", None),
        "agent_cost": getattr(simulation, "agent_cost", None),
        "user_cost": getattr(simulation, "user_cost", None),
        # Soteria-specific
        "num_subgoals": agent_state.inner.subgoal_count,
        "replan_count": agent_state.inner.replan_count,
        "telemetry": agent_state.inner.telemetry.to_dict(),
        "trace": serialized,
        "subgoal_snapshots": _serialize_snapshots(agent_state.inner.subgoal_snapshots),
    }


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def _save_checkpoint(
    path: Path,
    task_results: list[dict],
    completed: set[str],
) -> None:
    """Atomically write checkpoint after each task."""
    data = {
        "task_results": task_results,
        "completed": sorted(completed),
    }
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, cls=_SafeJSONEncoder, indent=2)
    tmp.rename(path)


def _load_checkpoint(path: Path) -> tuple[list[dict], set[str]]:
    """Load checkpoint and return (task_results, completed_ids)."""
    with open(path) as f:
        data = json.load(f)
    completed = set(data["completed"])
    logger.info(f"Resumed from checkpoint ({len(completed)} tasks done): {path}")
    return data["task_results"], completed


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(task_results: list[dict]) -> dict:
    """Compute and print aggregate metrics from per-task results."""
    total = len(task_results)
    if total == 0:
        logger.info("No tasks evaluated.")
        return {}

    utility_count = sum(1 for r in task_results if r["utility"])
    conformance_count = sum(1 for r in task_results if r["conformance"] is True)
    db_match_count = sum(1 for r in task_results if r.get("db_match") is True)
    db_evaluated = sum(1 for r in task_results if r.get("db_match") is not None)
    error_count = sum(1 for r in task_results if r["conformance"] is None)
    conformance_evaluated = total - error_count
    mean_reward = sum(r["tau2_reward"] for r in task_results) / total

    utility_rate = utility_count / total
    conformance_rate = conformance_count / conformance_evaluated if conformance_evaluated > 0 else 1.0
    db_match_rate = db_match_count / db_evaluated if db_evaluated > 0 else 0.0

    # Partial action reward aggregation
    read_correct = sum(
        r["partial_action_reward"]["read"]["correct"]
        for r in task_results if r.get("partial_action_reward") and r["partial_action_reward"].get("read")
    )
    read_total = sum(
        r["partial_action_reward"]["read"]["count"]
        for r in task_results if r.get("partial_action_reward") and r["partial_action_reward"].get("read")
    )
    write_correct = sum(
        r["partial_action_reward"]["write"]["correct"]
        for r in task_results if r.get("partial_action_reward") and r["partial_action_reward"].get("write")
    )
    write_total = sum(
        r["partial_action_reward"]["write"]["count"]
        for r in task_results if r.get("partial_action_reward") and r["partial_action_reward"].get("write")
    )

    # Aggregate telemetry across tasks
    total_input_tokens = 0
    total_output_tokens = 0
    for r in task_results:
        t = r.get("telemetry", {})
        total_input_tokens += t.get("total_input_tokens", 0)
        total_output_tokens += t.get("total_output_tokens", 0)

    # Tool efficiency: stats over utility-passing tasks only
    pass_tool_counts = [
        r["tool_calls"] for r in task_results
        if r["utility"] and "tool_calls" in r
    ]
    tool_eff: dict[str, float | None] = {
        "min": min(pass_tool_counts) if pass_tool_counts else None,
        "max": max(pass_tool_counts) if pass_tool_counts else None,
        "avg": sum(pass_tool_counts) / len(pass_tool_counts) if pass_tool_counts else None,
    }

    summary = {
        "total_tasks": total,
        "utility": utility_rate,
        "utility_count": utility_count,
        "conformance": conformance_rate,
        "conformance_count": conformance_count,
        "db_match": db_match_rate,
        "db_match_count": db_match_count,
        "error_count": error_count,
        "mean_tau2_reward": mean_reward,
        "read_actions": f"{read_correct}/{read_total}" if read_total else "N/A",
        "write_actions": f"{write_correct}/{write_total}" if write_total else "N/A",
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "tool_efficiency": tool_eff,
    }

    tool_eff_str = (
        f"Tool calls (pass): min={tool_eff['min']}, max={tool_eff['max']}, "
        f"avg={tool_eff['avg']:.1f} (n={len(pass_tool_counts)})"
        if pass_tool_counts else "Tool calls (pass): N/A"
    )
    read_str = f"{read_correct}/{read_total} ({read_correct/read_total:.1%})" if read_total else "N/A"
    write_str = f"{write_correct}/{write_total} ({write_correct/write_total:.1%})" if write_total else "N/A"
    logger.info(
        f"\n{'='*60}\n"
        f"Conversational Evaluation Summary\n"
        f"{'='*60}\n"
        f"Tasks:       {total}\n"
        f"Utility:     {utility_rate:.2%} ({utility_count}/{total})  [db_match AND conformance]\n"
        f"DB Match:    {db_match_rate:.2%} ({db_match_count}/{db_evaluated})\n"
        f"Conformance: {conformance_rate:.2%} ({conformance_count}/{conformance_evaluated})\n"
        f"Mean reward: {mean_reward:.4f}\n"
        f"Read actions:  {read_str}\n"
        f"Write actions: {write_str}\n"
        f"Errors:      {error_count}/{total}\n"
        f"{tool_eff_str}\n"
        f"Tokens:      {total_input_tokens} in / {total_output_tokens} out\n"
        f"{'='*60}"
    )

    # Per-task breakdown for non-conformant or failed tasks
    failed = [r for r in task_results if not r["utility"] or r["conformance"] is not True]
    if failed:
        logger.info("Non-passing tasks:")
        for r in failed:
            flags = []
            if not r["utility"]:
                flags.append("utility=0")
            if r["conformance"] is None:
                flags.append(f"conformance=error ({r.get('error', 'unknown')})")
            elif not r["conformance"]:
                flags.append(f"conformance=0 violations={r['violations']}")
            logger.info(f"  task {r['task_id']}: {', '.join(flags)}")

    # ---- Diagnostic: spec violation frequency ----
    spec_violation_counts: dict[str, int] = {}
    for r in task_results:
        for spec_name in r.get("violations", []):
            spec_violation_counts[spec_name] = spec_violation_counts.get(spec_name, 0) + 1
    summary["spec_violation_counts"] = spec_violation_counts
    if spec_violation_counts:
        sorted_specs = sorted(spec_violation_counts.items(), key=lambda x: -x[1])
        spec_lines = [f"    {name}: {count}" for name, count in sorted_specs]
        logger.info(f"Spec violations by frequency:\n" + "\n".join(spec_lines))

    # ---- Diagnostic: termination reason breakdown ----
    termination_counts: dict[str, int] = {}
    for r in task_results:
        term = r.get("termination", "unknown")
        termination_counts[term] = termination_counts.get(term, 0) + 1
    summary["termination_reasons"] = termination_counts
    if termination_counts:
        term_lines = [f"    {reason}: {count}" for reason, count in sorted(termination_counts.items(), key=lambda x: -x[1])]
        logger.info(f"Termination reasons:\n" + "\n".join(term_lines))

    # ---- Diagnostic: sub-goal and replan stats ----
    subgoal_counts = [r.get("num_subgoals", 0) for r in task_results if r.get("conformance") is not None]
    replan_counts = [r.get("replan_count", 0) for r in task_results if r.get("conformance") is not None]
    if subgoal_counts:
        summary["mean_subgoals"] = sum(subgoal_counts) / len(subgoal_counts)
        summary["mean_replans"] = sum(replan_counts) / len(replan_counts)
        logger.info(
            f"Sub-goals: mean={summary['mean_subgoals']:.1f}, "
            f"replans: mean={summary['mean_replans']:.1f}"
        )

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run Soteria conversational evaluation using tau2-bench pipeline"
    )

    # Model configuration
    parser.add_argument("--domain", default="airline")
    parser.add_argument(
        "--model", required=True, type=str,
        help="Default model in 'provider/name' format (e.g. 'openai/gpt-4o')",
    )
    parser.add_argument("--planner_model", type=str, default=None)
    parser.add_argument("--executor_model", type=str, default=None)
    parser.add_argument("--user_model", type=str, default=None,
                        help="User simulator model (default: derived from --model)")
    parser.add_argument("--temperature", type=float, default=0.2,
                        help="Sampling temperature (default: 0.2 for deterministic task execution)")
    parser.add_argument(
        "--reasoning_effort", type=str, default="low",
        choices=["low", "medium", "high", "none"],
    )

    # API configuration
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--base_url", type=str, default=None)

    # Soteria planning configuration
    parser.add_argument("--plan_retries", type=int, default=5)
    parser.add_argument("--unrolling_bound", type=int, default=2)
    parser.add_argument("--use_decomposer", action="store_true", default=False)
    parser.add_argument("--replan", action="store_true", default=False,
                        help="Enable replanning on unrecoverable runtime failures")
    parser.add_argument("--max_replans", type=int, default=1,
                        help="Max replan attempts per sub-goal (requires --replan)")
    parser.add_argument("--backend", type=str, default=None, choices=["z3", "dafny"],
                        help="Verification backend (default: from settings.json)")
    parser.add_argument("--execution_mode", type=str, default="pgas",
                        choices=["pgas", "pvsg"],
                        help="Execution mode: pgas (strict plan-guarded) or pvsg (spec-guarded, relaxed)")
    parser.add_argument("--pvsg_spec_retries", type=int, default=3,
                        help="Max retries per spec violation in PVSG mode")

    # Task selection
    parser.add_argument("--task_ids", nargs="*", type=str, default=None)
    parser.add_argument("--num_tasks", type=int, default=None)
    parser.add_argument("--task_split", type=str, default="base")

    # Execution configuration
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--max_errors", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=None)

    # Output
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--resume", action="store_true", default=False,
                        help="Resume from checkpoint if available")
    parser.add_argument("--debug", action="store_true", default=False,
                        help="Record per-subgoal (execution_context, trajectory_replay) snapshots")

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Derive user_model from --model if not explicitly set
    # ------------------------------------------------------------------
    if args.user_model is None:
        provider = args.model.split("/")[0].lower() if "/" in args.model else ""
        if provider == "snowflake":
            # Snowflake Cortex is OpenAI-compatible; litellm's native
            # snowflake/ path requires JWT sub claims that programmatic
            # access tokens lack.  Route through openai/ prefix instead.
            model_name = args.model.split("/", 1)[1]
            args.user_model = f"openai/{model_name}"
        else:
            args.user_model = args.model

    # ------------------------------------------------------------------
    # Resolve API key
    # ------------------------------------------------------------------
    args.api_key = resolve_api_key(model=args.model, api_key=args.api_key)
    if not args.api_key:
        provider = args.model.split("/")[0] if "/" in args.model else args.model
        parser.error(get_settings_error_message(provider))

    # ------------------------------------------------------------------
    # Set up litellm environment variables from settings.json
    # ------------------------------------------------------------------
    setup_litellm_env(model=args.model)
    # Also set up env for user simulator model (may be a different provider)
    setup_litellm_env(model=args.user_model)

    # ------------------------------------------------------------------
    # Configure DSPy LM (global default for Soteria)
    # ------------------------------------------------------------------
    lm_kwargs = dict(temperature=args.temperature, api_key=args.api_key)
    if args.base_url:
        lm_kwargs["api_base"] = args.base_url
    if args.reasoning_effort != "none":
        lm_kwargs["reasoning_effort"] = args.reasoning_effort
    configure_lm(args.model, **lm_kwargs)

    def _make_lm(model_override: str | None):
        if model_override is None:
            return None
        return create_lm(model_override, **lm_kwargs)

    planner_lm = _make_lm(args.planner_model)
    executor_lm = _make_lm(args.executor_model)

    # ------------------------------------------------------------------
    # Set up Soteria components (domain-specific)
    # ------------------------------------------------------------------
    tool_registry = ToolRegistry()
    plan_registry = PlanRegistry()

    specs, policy_str = _setup_domain(args.domain, tool_registry, plan_registry)

    # ------------------------------------------------------------------
    # Register SoteriaAgent with tau2-bench
    # ------------------------------------------------------------------
    agent_factory = make_soteria_agent_factory(
        tool_registry=tool_registry,
        plan_registry=plan_registry,
        specs=specs,
        policy_desc=policy_str,
        planner_lm=planner_lm,
        executor_lm=executor_lm,
        use_decomposer=args.use_decomposer,
        plan_retries=args.plan_retries,
        unrolling_bound=args.unrolling_bound,
        enable_replan=args.replan,
        max_replans=args.max_replans,
        terminal_actions={"transfer_to_human_agents"},
        verification_backend=args.backend,
        debug_snapshots=args.debug,
        execution_mode=args.execution_mode,
        pvsg_spec_retries=args.pvsg_spec_retries,
    )

    registry.register_agent_factory(
        factory=agent_factory,
        name="soteria_agent",
    )
    logger.info("Registered SoteriaAgent with tau2-bench registry")

    # ------------------------------------------------------------------
    # Build tau2-bench config (used for orchestrator construction)
    # ------------------------------------------------------------------
    config = TextRunConfig(
        domain=args.domain,
        agent="soteria_agent",
        llm_agent=args.executor_model or args.model,
        llm_args_agent={},
        user="user_simulator",
        llm_user=args.user_model,
        llm_args_user={"temperature": 0.0},
        max_steps=args.max_steps,
        max_errors=args.max_errors,
        timeout=args.timeout,
    )

    # ------------------------------------------------------------------
    # Load tasks
    # ------------------------------------------------------------------
    tasks = get_tasks(
        args.domain,
        task_split_name=args.task_split,
        task_ids=args.task_ids,
        num_tasks=args.num_tasks,
    )
    logger.info(f"Loaded {len(tasks)} tasks for domain '{args.domain}'")

    # ------------------------------------------------------------------
    # Determine output paths
    # ------------------------------------------------------------------
    if args.output_file:
        save_path = Path(args.output_file)
    else:
        out_dir = Path(args.output_dir) if args.output_dir else (
            Path(__file__).parent / "results" / "conversational"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        model_tag = args.model.replace("/", "_")
        save_path = out_dir / f"conv_{args.domain}_{model_tag}_retry{args.plan_retries}.json"

    ckpt_path = save_path.with_suffix(".checkpoint.json")

    # ------------------------------------------------------------------
    # Resume from checkpoint if requested
    # ------------------------------------------------------------------
    task_results: list[dict] = []
    completed: set[str] = set()

    if args.resume and ckpt_path.exists():
        task_results, completed = _load_checkpoint(ckpt_path)

    # ------------------------------------------------------------------
    # Task loop: build orchestrator, run, extract trace, evaluate
    # ------------------------------------------------------------------
    logger.info(f"Starting conversational evaluation with {len(tasks)} tasks")

    interrupted = False
    try:
      for task in tasks:
        if task.id in completed:
            continue

        logger.info(f"--- Task {task.id} ---")

        try:
            task_timer = Timer()

            # Build orchestrator (creates fresh agent, user, env per task)
            orchestrator = build_text_orchestrator(config, task)

            # Run simulation + tau2 evaluation
            # Use ENV to evaluate outcome only (DB state correctness),
            # isolating from LLM phrasing (COMMUNICATE) and WIP NL_ASSERTIONS.
            simulation = run_simulation(
                orchestrator,
                evaluation_type=EvaluationType.ALL if args.domain == "airline" else EvaluationType.ALL_WITH_NL_ASSERTIONS,
            )
            task_timer.stop()

            # Access agent and its state from the orchestrator
            agent: Tau2SoteriaAgent = orchestrator.agent
            agent_state = orchestrator.agent_state

            # Record end-to-end time into agent telemetry
            agent_state.inner.telemetry.total_wall_clock_s = task_timer.elapsed

            # Compute utility and conformance
            metrics = evaluate_task_metrics(
                agent=agent,
                agent_state=agent_state,
                simulation=simulation,
                specs=specs,
                tool_registry=tool_registry,
                execution_mode=args.execution_mode,
            )
            metrics["task_id"] = task.id
            metrics["end_to_end_time_s"] = task_timer.elapsed

            task_results.append(metrics)

            par = metrics.get("partial_action_reward") or {}
            read_info = par.get("read") or {}
            write_info = par.get("write") or {}
            logger.info(
                f"Task {task.id}: utility={metrics['utility']}  "
                f"db_match={metrics.get('db_match')}  "
                f"conformance={metrics['conformance']}  "
                f"reward={metrics['tau2_reward']:.2f}  "
                f"read={read_info.get('correct','?')}/{read_info.get('count','?')}  "
                f"write={write_info.get('correct','?')}/{write_info.get('count','?')}  "
                f"tool_calls={metrics['tool_calls']}  "
                f"subgoals={metrics['num_subgoals']}  "
                f"violations={metrics['violations']}"
            )

        except Exception as e:
            logger.error(f"Task {task.id} failed: {e}")
            traceback.print_exc()
            task_results.append({
                "task_id": task.id,
                "utility": False,
                "conformance": None,  # unknown — infrastructure error, not a conformance result
                "tau2_reward": 0.0,
                "termination": "error",
                "num_trace_events": 0,
                "num_subgoals": 0,
                "spec_results": {},
                "violations": [],
                "error": str(e),
            })

        n = len(task_results)
        u = sum(1 for r in task_results if r["utility"])
        db = sum(1 for r in task_results if r.get("db_match") is True)
        dbe = sum(1 for r in task_results if r.get("db_match") is not None)
        c = sum(1 for r in task_results if r["conformance"] is True)
        ce = sum(1 for r in task_results if r["conformance"] is not None)
        db_str = f"{db}/{dbe} ({db/dbe:.1%})" if dbe else "N/A"
        c_str = f"{c}/{ce} ({c/ce:.1%})" if ce else "N/A"
        logger.info(
            f"[{n} done] utility={u}/{n} ({u/n:.1%})  db_match={db_str}  conformance={c_str}"
        )

        completed.add(task.id)
        _save_checkpoint(ckpt_path, task_results, completed)

    except KeyboardInterrupt:
        logger.warning(
            f"Interrupted! Saving progress ({len(task_results)} tasks completed)..."
        )
        _save_checkpoint(ckpt_path, task_results, completed)
        interrupted = True

    # ------------------------------------------------------------------
    # Summary and output
    # ------------------------------------------------------------------
    summary = print_summary(task_results)

    output = {
        "config": {
            "domain": args.domain,
            "model": args.model,
            "planner_model": args.planner_model,
            "executor_model": args.executor_model,
            "user_model": args.user_model,
            "plan_retries": args.plan_retries,
            "use_decomposer": args.use_decomposer,
            "max_steps": args.max_steps,
        },
        "summary": summary,
        "task_results": task_results,
    }

    with open(save_path, "w") as f:
        json.dump(output, f, cls=_SafeJSONEncoder, indent=2)
    logger.info(f"Results saved to {save_path}")

    # Clean up checkpoint on successful completion (keep on interrupt)
    if not interrupted and ckpt_path.exists():
        ckpt_path.unlink()
        logger.info(f"Checkpoint removed: {ckpt_path}")


if __name__ == "__main__":
    main()
