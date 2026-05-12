#!/usr/bin/env python3
"""Debug script: execute a plan file and inspect llm_eval behavior."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(__file__))

from loguru import logger
from tools import setup_airline_tools
from soteria.utils.compile import ToolRegistry, PlanRegistry
from soteria.plan import Plan
from soteria.api import AgentLoop, configure_lm
from airline_setup import setup
from airline_specs import all_specs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan_file", help="Path to .plan file")
    parser.add_argument("--task", default="Execute the plan", help="Task prompt")
    parser.add_argument("--model", default="openai/gpt-5.4-mini")
    parser.add_argument("--reasoning_effort", default="medium")
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument("--base_url", default="https://api.openai.com/v1/")
    parser.add_argument("--api_key", default=os.environ.get("OPENAI_KEY", ""))
    args = parser.parse_args()

    tool_registry = ToolRegistry()
    plan_registry = PlanRegistry()

    # Detect plan names to skip when loading built-ins
    import re
    with open(args.plan_file) as f:
        plan_str = f.read()
    target_names = set(re.findall(r'^plan\s+(\w+)\s*\{', plan_str, re.MULTILINE))

    setup(tool_registry, plan_registry, skip_plans=target_names)
    specs = all_specs()

    configure_lm(args.model, api_base=args.base_url, api_key=args.api_key,
                 reasoning_effort=args.reasoning_effort)

    plans = Plan.parse_from(plan_str, tool_registry, plan_registry)
    plan_name = list(plans.keys())[0]
    plan = plans[plan_name]

    agent_loop = AgentLoop(
        plan=plan, tool_registry=tool_registry, plan_registry=plan_registry,
        specs=specs, verify=False,
    )

    result = agent_loop.run(task=args.task, max_steps=args.max_steps)
    print(f"\nResult: success={result.success}")
    if result.halt is not None:
        print(f"Halt: action={result.halt.action}")

if __name__ == "__main__":
    main()
