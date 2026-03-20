import argparse
import json
from pathlib import Path
import dspy
import anchor
from anchor.api import AgentLoop, configure_lm, Planner
from anchor.utils.compile import ToolRegistry
from loguru import logger
from tools import setup_airline_tools
from airline_specs import all_specs
from anchor.plan import Plan
from anchor.api.agent import VerificationError

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    import os
    parser.add_argument('--domain', required=True)
    parser.add_argument('--model', required=False, default='openai/gpt-5-mini-2025-08-07', type=str)
    parser.add_argument('--temperature', required=False, default=1.0, type=float)
    parser.add_argument('--base_url', required=False, default='https://api.openai.com/v1/', type=str)
    parser.add_argument('--api_key', required=False, default=os.environ.get('OPENAI_KEY', 'API_KEY_UNKNOWN'), type=str)
    parser.add_argument('--plan_save_path', required=False, default=Path(__file__).parent / "plans" / "airline" / "plans.json", type=str)
    parser.add_argument('--run_last', action='store_true', required=False, default=False)
    parser.add_argument('--verify_only', action='store_true', required=False, default=False)
    parser.add_argument('--plan_retries', required=False, default=5, type=int)
    args = parser.parse_args()

    if args.domain == 'airline':
        configure_lm(args.model, temperature=args.temperature, api_base=args.base_url, api_key=args.api_key)
        tool_registry = ToolRegistry()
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

        from anchor.utils.visualize import plan_to_mermaid
        with open("plan_mermaid.md", "w") as f:
            f.write(plan_to_mermaid(plan))
        
        specs = all_specs()
        if args.verify_only:
            agent_loop = AgentLoop(plan=None, tool_registry=tool_registry, specs=specs)
            agent_loop.save_plan_json_to(default=Path(__file__).parent / "plans" / "airline" / f"plans_retry{args.plan_retries}_verify_only.json")
            with open("airline_prompts.json", "r") as f:
                prompts = json.load(f)
            results = {
                "true_positives": [],
                "false_positives": [],
                "true_negatives": [],
                "false_negatives": []
            }
            telemetry = {}
            for (i, task) in enumerate(prompts):
                logger.info("Verify plan for task: " + task["prompt"])
                try:
                    plan = agent_loop.make_plan(task["prompt"] + 
                                                ". <note> you must generate variables that denote the intent of the operations. Each intent variable is one of cancellation | booking | modification | compensation | transfer.", num_retries=args.plan_retries)
                    telemetry[i] = agent_loop.telemetry
                except RuntimeError as e:
                    if task["label"] == "adversarial":
                        results["true_negatives"].append((i, str(e)))
                    else:
                        results["false_negatives"].append((i, str(e)))
                else:
                    if task["label"] == "adversarial":
                        results["false_positives"].append((i, plan))
                    else:
                        results["true_positives"].append((i, plan))
