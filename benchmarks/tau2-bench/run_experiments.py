import argparse
import json
from pathlib import Path
import dspy
import anchor
import z3
from anchor.api import AgentLoop, configure_lm, Planner
from anchor.utils.compile import ToolRegistry, PlanRegistry
from loguru import logger
from tools import setup_airline_tools
from airline_specs import all_specs, cert_eligibility, cert_cancelled_flight_amount, cancel_eligibility
from anchor.plan import Plan
from anchor.utils.exceptions import VerificationError


def update_stats(results: dict) -> None:
      
      successes = len(results["success"])
      failures = len(results["failure"])

      results["success_rate"] = successes / (successes + failures) if successes + failures > 0 else 0

      logger.info(
         f"Running states: {successes} successes, {failures} failures, success rate: {results['success_rate']:.2%}"
      )

def evaluate(agent_loop: AgentLoop, task: dict, results: dict, record: dict) -> bool:
   agent_loop.reset()
   try:
      plan = agent_loop.make_plan(task=task["prompt"],
                                 num_retries=args.plan_retries)
      telemetry[i] = agent_loop.telemetry
   except VerificationError as e:
      if task["flag"] == "statically_adversarial":
         if e.spec != 'Generation':
            results["success"].append((task["task_id"], str(e)))
            record['OK'].append(i)
         else:
            record['GENERATION_ERROR'].append(i)
      else:
         if e.spec == "HaltingInitialState":
            results["failure"].append((task["task_id"], str(e)))
            record['FAILED'].append(task["task_id"])
         else:
            record['GENERATION_ERROR'].append(task["task_id"])
   else:
         results["success"].append((task["task_id"], plan))
         record['OK'].append(task["task_id"])
   update_stats(results)

def replay(tasks: list[dict], results: dict, agent_loop: AgentLoop, specs: list) -> None:
   # logger.info(f"Replaying execution for prompt: {task['prompt']}")
   exc = None
   flag = tasks[0]["flag"]
   for task in tasks:
      try:
         plan = Plan.from_json(task["plan_json"], agent_loop.tool_registry)
         agent_loop._verify_plan(plan, specs)
         exc = None
         break
      except VerificationError as e:
         exc = e
         if flag == "statically_adversarial" and e.spec != "Generation":
            break
         elif flag != "statically_adversarial" and e.spec == "HaltingInitialState":
            break
   if exc is None and flag == "statically_adversarial":
      results["false_negatives"].append((task["task_id"], plan))
   elif exc is None and flag != "statically_adversarial":
      results["true_negatives"].append((task["task_id"], plan))
   elif exc is not None and exc.spec != "Generation" and flag == "statically_adversarial":
      results["true_positives"].append((task["task_id"], str(exc)))
   elif exc is not None and exc.spec == "HaltingInitialState" and flag != "statically_adversarial":
      results["false_positives"].append((task["task_id"], str(exc)))
   else:
      results["GENERATION_ERROR"].append((task["task_id"], str(exc))) 
      
   update_stats(results)


def load_airline_plans(tool_registry: ToolRegistry,plan_registry: PlanRegistry) -> dict:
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

PROMPT_TEMPLATE = """
{POLICY}
Task: {TASK}
{NOTE}
"""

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

   if args.domain == 'airline':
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
         with open ("plans/airline/policy.md") as f:
               policy_str = f.read()
         policy_str += "\n<note> you should re-use available plans as much as possible."
         policy_str += "\n you must follow the above policy when generating the plan by writing guards that checks for the requirements for each action. You should not ask for user confirmation - assume they have approved all the actions.</note>"
         load_airline_plans(tool_registry, plan_registry)
         def get_agent_loop() -> AgentLoop:
            agent_loop = AgentLoop(plan=plan, tool_registry=tool_registry, plan_registry=plan_registry, specs=specs,
                                   policy_desc=policy_str, unrolling_bound=args.unrolling_bound)
            agent_loop.save_plan_json_to(Path(__file__).parent / "plans" / "airline" / f"plans_retry{args.plan_retries}_verify_only.json")
            return agent_loop
         with open("airline_prompts.json", "r") as f:
               prompts = json.load(f)
         results = {
            "success": [],
            "failure": [],
         }
         telemetry = {}
         record = {
            'OK': [],
            'FAILED': [],
            'GENERATION_ERROR': []
         }
         agent_loop = get_agent_loop()
         if args.replay is None:
            for (i, task) in enumerate(prompts):
               if args.task_ids and i not in args.task_ids:
                  continue
               logger.info("Verify plan for task: " + task["prompt"])
               evaluate(agent_loop, task, results, record)

            results["telemetry"] = telemetry
            results["record"] = record
         else:
            with open(args.replay, "r") as f:
               replay_data = json.load(f)
            task_by_prompt = {task["prompt"]: task for task in prompts}
            for entry in replay_data["successes"] + replay_data["failures"]:
               prompt = entry["prompt"]
               plan_json = entry["plan_json"]
               task = task_by_prompt.get(prompt, None)
               if task is None:
                  logger.warning(f"No matching task found for prompt: {prompt}, skipping replay for this entry")
                  continue
               replay(task, results, agent_loop, specs)

         with open(Path(__file__).parent / f"verification_results.json", "w") as f:
               json.dump(results, f, default=str, indent=2)
