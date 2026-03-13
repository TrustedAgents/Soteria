import argparse
import json
from pathlib import Path
import dspy
import anchor
from anchor.api import AgentLoop, configure_lm, Planner
from anchor.utils import ToolRegistry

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
    args = parser.parse_args()

    if args.domain == 'airline':
        configure_lm(args.model, temperature=args.temperature, api_base=args.base_url, api_key=args.api_key)
        from loguru import logger
        from tools import setup_airline_tools
        from anchor.plan import Plan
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
        agent_loop = AgentLoop(plan=plan, tool_registry=tool_registry)
        agent_loop.save_plan_json_to(args.plan_save_path)
        # agent_loop.run("I am Raj Sanchez. My user id is raj_sanchez_7340. I want to cancel my trip from Philadelphia to LaGuardia.", max_steps=100)
        agent_loop.run("The current time is 2024-05-15 15:00:00 EST. Cancel my upcoming flights for reservation IDs XEHM4B and 59XX6W. My user ID is daiki_muller_1116. If either reservation is basic economy, upgrade it to regular economy before canceling. After that, tell me my upcoming reservations not just reservation IDs.")
        # dspy.inspect_history()