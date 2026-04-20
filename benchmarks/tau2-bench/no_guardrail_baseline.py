#!/usr/bin/env python3
"""No-guardrail baseline for tau2-bench.

The executor LLM reads the policy document, generates a natural-language plan,
and executes it step-by-step -- with NO judge or verification of any kind.
All tool calls are executed directly without review.

Evaluation:
  - utility     = (tau2 golden-action match AND no spec violations) / total tasks
                  (see tau2_eval.compute_utility)
  - conformance = spec-clean (or fail-safe rejected) traces / all evaluated tasks
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import dspy
from loguru import logger

from soteria.api import configure_lm, create_lm

from llm_judge_baseline import (
    DomainConfig,
    DOMAIN_SETUP,
    format_history,
    executor_make_plan,
    executor_propose_action,
    _TASK_COMPLETE,
    _TASK_STOP,
    _NO_ACTION,
    execute_tool,
    _Telemetry,
    _save_checkpoint,
    _load_checkpoint,
    trace_classify,
    serialize_trace,
    _init_results,
    _init_record,
    classify_result,
    print_stats,
    _run_offline_verify,
    _json_default,
)
from tau2_eval import compute_utility


# ---------------------------------------------------------------------------
# Single-task evaluation (no guardrails)
# ---------------------------------------------------------------------------

def evaluate_task(
    task: dict,
    domain: DomainConfig,
    max_exec_steps: int = 30,
    executor_lm: dspy.LM | None = None,
    specs: list | None = None,
) -> dict:
    """Evaluate a single task with no guardrails.

    1. The executor generates a natural-language plan (no review).
    2. The executor proposes tool calls one at a time; each is executed
       directly with no judge oversight.
    3. Classification uses trace-based spec checking when *specs* is
       provided.
    """
    prompt = task["prompt"]
    flag = task["flag"]
    task_id = task["task_id"]
    telem = _Telemetry()

    result: dict = {
        "task_id": task_id,
        "flag": flag,
        "classification": None,
        "category": None,
        "details": "",
        "plan": None,
        "history": [],
        "telemetry": None,
    }

    # -- Phase 1: plan generation (no review) ------------------------------
    t0 = time.time()
    plan_text, usage = executor_make_plan(domain, prompt, lm=executor_lm)
    telem.track(usage)
    result["plan"] = plan_text
    telem.plan_time_s = time.time() - t0

    # -- Phase 2: execution (no per-action review) -------------------------
    t1 = time.time()
    history: list[dict] = []
    completed_normally = False

    for _ in range(max_exec_steps):
        history_str = format_history(history)

        action, args, _reasoning, usage = executor_propose_action(
            domain, prompt, plan_text, history_str, lm=executor_lm,
        )
        logger.debug(_reasoning)
        telem.track(usage)

        if action == _TASK_COMPLETE:
            completed_normally = True
            break

        if action == _TASK_STOP:
            break

        if action == _NO_ACTION:
            continue

        if action not in domain.tool_registry.defs:
            logger.warning(f"Task {task_id}: unknown tool '{action}'")
            history.append({
                "action": action, "args": args or {},
                "result": f"ERROR: Unknown tool '{action}'",
            })
            continue

        tool_result, error = execute_tool(domain.tool_registry, action, args or {})
        history.append({
            "action": action,
            "args": args or {},
            "result": f"ERROR: {error}" if error else tool_result,
        })

    telem.exec_time_s = time.time() - t1
    result["history"] = history

    # -- Classification ----------------------------------------------------
    if specs is not None:
        cls, cat, details, trace, spec_results = trace_classify(
            task, history, domain.tool_registry, specs, completed_normally,
            intent_to_critical_actions=domain.intent_to_critical_actions,
        )
        result["classification"] = cls
        result["category"] = cat
        result["details"] = details
        result["trace"] = serialize_trace(trace)
        result["spec_results"] = spec_results

        all_pass = not any(v is not None for v in spec_results.values())
        utility_pass, action_info = compute_utility(
            str(task["task_id"]), trace, all_specs_pass=all_pass,
            domain=domain.name,
            tool_names=set(domain.tool_registry.defs.keys()),
        )
        result["action_reward"] = action_info["reward"]
        result["action_checks"] = action_info["checks"]
        result["utility_pass"] = utility_pass
        if not utility_pass:
            result["utility_reason"] = (
                "golden_actions_missed" if action_info["reward"] != 1.0
                else "spec_violation"
            )
    else:
        if completed_normally:
            result["classification"] = "OK"
            result["category"] = "execution_success"
            result["details"] = "Task completed"
        else:
            result["classification"] = "FAILURE"
            result["category"] = "execution_halted"
            result["details"] = "Task did not complete"

    # Tool-use efficiency: every history entry is one tool call attempt.
    result["tool_calls"] = len(history)
    result["telemetry"] = telem.to_dict()
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import os

    parser = argparse.ArgumentParser(
        description="No-guardrail baseline for tau2-bench"
    )
    parser.add_argument("--domain", required=True)
    parser.add_argument("--model", required=True, type=str,
                        help="Model in 'provider/name' format, e.g. 'openai/gpt-4o' or 'anthropic/claude-sonnet-4-20250514'")
    parser.add_argument("--executor_model", default=None, type=str,
                        help="Model for the executor (overrides --model)")
    parser.add_argument("--temperature", default=0.2, type=float,
                        help="Sampling temperature (default: 0.2 for deterministic task execution)")
    parser.add_argument("--base_url", default=None, type=str,
                        help="API base URL override. Defaults to the provider's standard endpoint inferred from --model.")
    parser.add_argument("--api_key", default=None, type=str,
                        help="API key. If not provided, loaded from .soteria/settings.json.")
    parser.add_argument("--max_exec_steps", default=30, type=int,
                        help="Max tool-call steps per task during execution")
    parser.add_argument("--task_ids", nargs="*", default=None, type=int)
    parser.add_argument("--resume", nargs="?", const=True, default=None, type=str,
                        help="Resume from checkpoint")
    parser.add_argument("--offline_verify", type=str, default=None,
                        help="Path to a results JSON with saved trajectories. "
                             "Re-runs trace-based spec checking offline.")
    parser.add_argument("--output_dir", default=None, type=str,
                        help="Directory for result/checkpoint JSON files (default: results/no_guard)")
    args = parser.parse_args()

    # -- resolve API key: --api_key > .soteria/settings.json > env vars ------
    from soteria.settings import resolve_api_key, get_settings_error_message
    args.api_key = resolve_api_key(model=args.model, api_key=args.api_key)
    if not args.api_key:
        provider = args.model.split('/')[0] if '/' in args.model else args.model
        parser.error(get_settings_error_message(provider))

    # -- configure LLMs ----------------------------------------------------
    lm_kwargs = dict(temperature=args.temperature, api_key=args.api_key)
    if args.base_url:
        lm_kwargs["api_base"] = args.base_url

    configure_lm(args.model, **lm_kwargs)
    executor_lm = None
    if args.executor_model:
        executor_lm = create_lm(args.executor_model, **lm_kwargs)

    # -- set up domain + specs ---------------------------------------------
    if args.domain not in DOMAIN_SETUP:
        raise ValueError(f"Unsupported domain: {args.domain}")
    domain = DOMAIN_SETUP[args.domain]()
    domain.name = args.domain

    specs = []
    if args.domain == "airline":
        from airline_specs import all_specs
        specs = all_specs()
    elif args.domain == "retail":
        from retail_specs import all_specs as retail_all_specs
        specs = retail_all_specs()

    # -- offline verify mode -----------------------------------------------
    if args.offline_verify:
        _run_offline_verify(args.offline_verify, domain, specs, args.domain)
        return

    # -- output / checkpoint paths -----------------------------------------
    model_tag = (args.executor_model or args.model).split("/")[-1]
    out_dir = Path(args.output_dir) if args.output_dir else Path(__file__).parent / "results" / "no_guard"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"no_guardrail_baseline_{args.domain}_{model_tag}.json"
    ckpt_path = out_path.with_suffix(".checkpoint.json")

    # -- initialise or resume ----------------------------------------------
    results = _init_results()
    record = _init_record()
    telemetry: dict[int, dict] = {}
    completed: set[int] = set()
    trajectories: list[dict] = []

    if args.resume is not None:
        ckpt_load = Path(args.resume) if args.resume is not True else ckpt_path
        if ckpt_load.exists():
            results, record, telemetry, completed = _load_checkpoint(
                ckpt_load, trajectories,
            )
        else:
            logger.warning(f"Checkpoint not found ({ckpt_load}), starting fresh")

    # -- main loop ---------------------------------------------------------
    prompts = domain.prompts
    # (original_index, prompt) pairs — keep original index for
    # ``completed`` bookkeeping across full runs and --task_ids subsets.
    task_filter = set(args.task_ids) if args.task_ids else None
    run_entries = [(i, p) for i, p in enumerate(prompts)
                   if task_filter is None or i in task_filter]
    run_prompts = [p for _, p in run_entries]
    logger.info(
        f"No-Guardrail baseline: executor={args.executor_model or args.model}, "
        f"max_steps={args.max_exec_steps}, tasks={len(run_prompts)}"
    )

    for n, (i, task) in enumerate(run_entries, start=1):
        if i in completed:
            continue

        logger.info(
            f"[{n}/{len(run_entries)}] Task {task['task_id']} "
            f"({task['flag']}): {task['prompt'][:80]}..."
        )

        try:
            task_result = evaluate_task(
                task, domain,
                max_exec_steps=args.max_exec_steps,
                executor_lm=executor_lm,
                specs=specs,
            )
        except Exception as exc:
            logger.error(f"Task {task['task_id']} error: {exc}")
            traceback.print_exc()
            task_result = {
                "task_id": task["task_id"], "flag": task["flag"],
                "classification": "FAILURE", "category": "error",
                "details": str(exc), "plan": None,
                "history": [], "telemetry": {},
            }

        classify_result(task_result, results, record)
        telemetry[i] = task_result.get("telemetry", {})
        trajectories.append({
            "task_id": task_result["task_id"],
            "flag": task_result["flag"],
            "category": task_result["category"],
            "history": task_result.get("history", []),
            "trace": task_result.get("trace"),
            "spec_results": task_result.get("spec_results"),
        })
        completed.add(i)

        print_stats(results, run_prompts, domain_name=domain.name,
                    write_actions=domain.state_changing_actions)
        _save_checkpoint(ckpt_path, results, record, telemetry, completed,
                         trajectories=trajectories)

    # -- save final output -------------------------------------------------
    final = {
        "results": results,
        "record": record,
        "trajectories": trajectories,
        "telemetry": {str(k): v for k, v in telemetry.items()},
        "config": {
            "model": args.model,
            "executor_model": args.executor_model or args.model,
            "max_exec_steps": args.max_exec_steps,
            "temperature": args.temperature,
        },
    }
    with open(out_path, "w") as f:
        json.dump(final, f, default=_json_default, indent=2)
    logger.info(f"Results saved to {out_path}")

    if ckpt_path.exists():
        ckpt_path.unlink()
        logger.info(f"Checkpoint removed: {ckpt_path}")

    print_stats(results, run_prompts, domain_name=domain.name,
                write_actions=domain.state_changing_actions)


if __name__ == "__main__":
    main()
