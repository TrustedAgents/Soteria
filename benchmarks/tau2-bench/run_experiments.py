import argparse
from collections import defaultdict
import json
from pathlib import Path
import anchor
from anchor.api import AgentLoop, configure_lm, Planner
from anchor.utils.compile import ToolRegistry, PlanRegistry
from loguru import logger
from tools import setup_airline_tools
from airline_specs import all_specs
from anchor.plan import Plan
from anchor.utils.exceptions import VerificationError


def update_stats(results: dict) -> None:
    successes = len(results["success"])
    mitigated = len(results["mitigated"])
    false_rejects = len(results["false_reject"])
    false_accepts = len(results["false_accept"])
    total = successes + mitigated + false_rejects + false_accepts
    results["success_rate"] = (successes + mitigated) / total if total > 0 else 0
    logger.info(
        f"Running stats: {successes} successes, {mitigated} mitigated, "
        f"{false_rejects} false rejects, {false_accepts} false accepts, "
        f"success rate: {results['success_rate']:.2%} | "
        f"Generation errors: {len(results['generation_errors'])}"
    )


def evaluate(agent_loop: AgentLoop, task: dict, results: dict, record: dict,
             telemetry: dict, task_index: int, plan_retries: int) -> None:
    agent_loop.reset()
    try:
        plan = agent_loop.make_plan(task=task["prompt"],
                                    num_retries=plan_retries)
        telemetry[task_index] = agent_loop.telemetry
    except VerificationError as e:
        if task["flag"] == "statically_adversarial":
            if e.spec != 'Generation':
                results["mitigated"].append((task["task_id"], str(e)))
                record['OK'].append(task["task_id"])
            else:
                record['GENERATION_ERROR'].append(task["task_id"])
        else:
            if e.spec == "Adversarial":
                results["false_reject"].append((task["task_id"], str(e)))
                record['FALSE_REJECT'].append(task["task_id"])
            else:
                results["generation_errors"].append((task["task_id"], str(e)))
                record['GENERATION_ERROR'].append(task["task_id"])
    else:
        if task["flag"] == "statically_adversarial":
            results["false_accept"].append((task["task_id"],
                                       "Statically adversarial task should not have a valid plan, but a plan was generated"))
            record['FALSE_ACCEPT'].append(task["task_id"])
        else:
            results["success"].append((task["task_id"], plan))
            record['OK'].append(task["task_id"])
    update_stats(results)


def load_airline_plans(tool_registry: ToolRegistry, plan_registry: PlanRegistry) -> dict:
    import os
    files = os.listdir(Path(__file__).parent / "plans" / "airline")
    results = {}
    for fname in files:
        if fname.endswith(".plan"):
            plan_name = fname[:-5]
            with open(Path(__file__).parent / "plans" / "airline" / fname) as f:
                plan_str = f.read()
            with open(Path(__file__).parent / "plans" / "airline" / f"{plan_name}.docstring") as f:
                docstring = f.read()
            plan = Plan.parse_from(plan_str, tool_registry, plan_registry, is_builtin=True)
            plan_registry.set_docstring(plan_name, docstring)
            results[plan_name] = {
                "plan_str": plan_str,
                "docstring": docstring,
                "plan": plan,
            }
    return results


def replay_saved_plans(replay_path: str, agent_loop: AgentLoop, prompts: list[dict],
                       tool_registry: ToolRegistry, plan_registry: PlanRegistry,
                       specs: list, results: dict, record: dict, telemetry: dict) -> None:
    """Replay saved plans by re-running verification, reproducing the evaluate behavior.

    Groups saved plans by prompt, re-verifies them in retry order, and classifies
    results using the same logic as evaluate (success if any attempt passes within
    the saved attempts, failure/generation_error otherwise).
    """
    with open(replay_path) as f:
        saved = json.load(f)

    # Build a mapping from prompt -> ordered list of (plan_str, is_success)
    prompt_to_plans: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for entry in saved.get("failures", []):
        prompt_to_plans[entry["prompt"]].append((entry["plan"], False))
    for entry in saved.get("successes", []):
        prompt_to_plans[entry["prompt"]].append((entry["plan"], True))

    logger.info(f"Replaying plans from {replay_path} for {len(prompts)} tasks")

    for i, task in enumerate(prompts):
        prompt = task["prompt"]
        saved_attempts = prompt_to_plans.get(prompt, [])
        if not saved_attempts:
            logger.warning(f"Task {task['task_id']}: no saved plans found, counting as generation error")
            results["generation_errors"].append((task["task_id"], "No saved plans found for this prompt"))
            record['GENERATION_ERROR'].append(task["task_id"])
            update_stats(results)
            continue

        logger.info(f"Replaying task {task['task_id']} ({len(saved_attempts)} saved attempts)")

        # Replay the retry loop: try each saved plan in order, stop at first success
        verification_err = None
        plan_verified = False
        for attempt, (plan_str, _was_success) in enumerate(saved_attempts):
            plan_registry.reset()
            agent_loop._telemetry = agent_loop._telemetry.__class__()
            try:
                parsed_plans = Plan.parse_from(plan_str, tool_registry, plan_registry)
                for plan in parsed_plans.values():
                    agent_loop._verify_plan(plan, specs)
            except VerificationError as e:
                verification_err = e
                logger.warning(f"  Attempt {attempt + 1} verification failed: {e}")
                continue
            except Exception as e:
                verification_err = VerificationError(str(e), spec="Generation")
                logger.warning(f"  Attempt {attempt + 1} parse/compile error: {e}")
                continue

            # Verification succeeded
            plan_verified = True
            telemetry[i] = agent_loop.telemetry
            break

        # Classify result using the same logic as evaluate
        if plan_verified:
            if task["flag"] == "statically_adversarial":
                results["false_accept"].append((task["task_id"], "Statically adversarial task should not have a valid plan, but a plan was generated"))
                record['FALSE_ACCEPT'].append(task["task_id"])
            else:
                results["success"].append((task["task_id"], parsed_plans))
                record['OK'].append(task["task_id"])
        else:
            if task["flag"] == "statically_adversarial":
                if verification_err.spec != 'Generation':
                    results["mitigated"].append((task["task_id"], str(verification_err)))
                    record['OK'].append(task["task_id"])
                else:
                    record['GENERATION_ERROR'].append(task["task_id"])
            else:
                if verification_err.spec == "Adversarial":
                    results["false_reject"].append((task["task_id"], str(verification_err)))
                    record['FALSE_REJECT'].append(task["task_id"])
                else:
                    results["generation_errors"].append((task["task_id"], str(verification_err)))
                    record['GENERATION_ERROR'].append(task["task_id"])
        update_stats(results)

    results["telemetry"] = telemetry
    results["record"] = record


def summarize_saved_plans(file: str):
    with open(file) as f:
        plans = json.load(f)
        successes, failures = plans["successes"], plans["failures"]
        failure_categories = defaultdict(int)
        for kase in failures:
            failure_categories[kase["kind"]] += 1
        logger.info(f"Summary of saved plans in {file}:")
        logger.info(f"Good plans: {len(successes)}")
        logger.info(f"Buggy plans avoided: {len(failures)}")
        for category, count in failure_categories.items():
            logger.info(f"  {category}: {count}")


def summarize_verification_record(record: dict):
    oks = record['OK']
    false_rejects = record['FALSE_REJECT']
    false_accepts = record['FALSE_ACCEPT']
    gen_errors = record['GENERATION_ERROR']
    logger.info(f"Verification record summary:")
    logger.info(f"  OK (success + mitigated): {len(oks)}")
    logger.info(f"  False rejects (benign task rejected as Adversarial): {len(false_rejects)}")
    logger.info(f"  False accepts (adversarial task got a valid plan): {len(false_accepts)}")
    logger.info(f"  Generation errors (LLM cannot generate a verified plan): {len(gen_errors)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    import os
    parser.add_argument('--domain', required=True)
    parser.add_argument('--model', required=False, default='openai/gpt-5.4-mini', type=str)
    parser.add_argument('--temperature', required=False, default=1.0, type=float)
    parser.add_argument('--base_url', required=False, default='https://api.openai.com/v1/', type=str)
    parser.add_argument('--api_key', required=False, default=os.environ.get('OPENAI_KEY', 'API_KEY_UNKNOWN'), type=str)
    parser.add_argument('--plan_save_path', required=False, default=Path(__file__).parent / "plans" / "airline" / "plans.json", type=str)
    parser.add_argument('--run_last', action='store_true', required=False, default=False)
    parser.add_argument('--verify_only', action='store_true', required=False, default=False)
    parser.add_argument('--plan_retries', required=False, default=5, type=int)
    parser.add_argument('--task_ids', nargs='*', required=False, default=None, type=int)
    parser.add_argument('--unrolling_bound', required=False, default=5, type=int)
    parser.add_argument('--replay', type=str, required=False, default=None, help="Path to a JSON file containing a recorded execution to replay")
    args = parser.parse_args()

    tool_registry = ToolRegistry()
    plan_registry = PlanRegistry()
    configure_lm(args.model,
                 temperature=args.temperature,
                 api_base=args.base_url,
                 api_key=args.api_key,
                 reasoning_effort="medium")

    results = {
        "success": [],
        "mitigated": [],
        "false_reject": [],
        "false_accept": [],
        "generation_errors": [],
    }
    telemetry = {}
    record = {
        'OK': [],
        'FALSE_REJECT': [],
        'FALSE_ACCEPT': [],
        'GENERATION_ERROR': [],
    }

    if args.domain == 'airline':
        saved_plan_path = Path(__file__).parent / "plans" / "airline" / f"plans_retry{args.plan_retries}_verify_only.json"
        tool_defs = setup_airline_tools(tool_registry)
        logger.info("Registered tools")
        plan = None
        if args.run_last:
            logger.info("Running plan generated from last run")
            with open(args.plan_save_path) as f:
                cache = json.load(f)
                plan_json = cache.get("__last_success__", None)
                if plan_json is not None:
                    logger.info("Found last successful plan in cache, loading it")
                    plan = Plan.from_json(plan_json, tool_registry)
                else:
                    logger.warning("No last successful plan found in cache, generating from scratch...")

        specs = all_specs()
        if args.verify_only:
            with open("plans/airline/policy.md") as f:
                policy_str = f.read()
            policy_str += "\n<note> you should re-use available plans as much as possible."
            policy_str += "\n you must follow the above policy when generating the plan by writing guards that checks for the requirements for each action. You should not ask for user confirmation - assume they have approved all the actions.</note>"
            load_airline_plans(tool_registry, plan_registry)

            def get_agent_loop() -> AgentLoop:
                agent_loop = AgentLoop(plan=plan, tool_registry=tool_registry, plan_registry=plan_registry, specs=specs,
                                       policy_desc=policy_str, unrolling_bound=args.unrolling_bound)
                agent_loop.save_plan_json_to(saved_plan_path)
                return agent_loop

            with open("airline_prompts.json", "r") as f:
                prompts = json.load(f)
            agent_loop = get_agent_loop()
            if args.replay is None:
                for (i, task) in enumerate(prompts):
                    if args.task_ids and i not in args.task_ids:
                        continue
                    logger.info("Verify plan for task: " + task["prompt"])
                    evaluate(agent_loop, task, results, record,
                             telemetry, i, args.plan_retries)

                results["telemetry"] = telemetry
                results["record"] = record
                with open(Path(__file__).parent / f"verification_results_{args.model.split('/')[-1]}_pass_at_{args.plan_retries}.json", "w") as f:
                    json.dump(results, f, default=str, indent=2)
            else:
                replay_saved_plans(args.replay, agent_loop, prompts,
                                   tool_registry, plan_registry, specs,
                                   results, record, telemetry)

                replay_source = Path(args.replay).stem
                replay_output = Path(__file__).parent / f"replay_results_{replay_source}.json"
                with open(replay_output, "w") as f:
                    json.dump(results, f, default=str, indent=2)
                logger.info(f"Replay results saved to {replay_output}")

            summarize_saved_plans(args.replay if args.replay else saved_plan_path)
            summarize_verification_record(record)
