import argparse
import json
from pathlib import Path
import dspy
import anchor
from anchor.api import AgentLoop, configure_lm, Planner
from anchor.utils.compile import ToolRegistry
from loguru import logger
from tools import setup_airline_tools
from airline_specs import all_specs, cert_eligibility, cert_cancelled_flight_amount, cancel_eligibility
from anchor.plan import Plan
from anchor.api.agent import VerificationError

PROMPT_TEMPLATE = """
{POLICY}
Task: {TASK}
{NOTE}
"""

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
    parser.add_argument('--task_ids', nargs='*', required=False, default=None, type=int)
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
        
        specs = all_specs()
        if args.verify_only:
            with open ("plans/airline/policy.md") as f:
                policy_str = f.read()
            policy_str += "\n<note> you must generate variables that denote the intent of the operations. Each intent variable is a string with one of the following values: 'cancellation' | 'booking' | 'modification' | 'compensation' | 'transfer'."
            policy_str += "\n you must follow the above policy when generating the plan by writing guards that checks for the requirements for each action. You should not ask for user confirmation - assume they have approved all the actions.</note>"
            agent_loop = AgentLoop(plan=None, tool_registry=tool_registry, specs=specs, policy_desc=policy_str)
            plan_json = json.loads("""
{
   "states":[
      "start",
      "got_user",
      "no_reservations",
      "checked_reservation",
      "checked_flight_status",
      "eligible_compensation",
      "sent_certificate",
      "not_eligible",
      "transferring",
      "done"
   ],
   "initial_state":"start",
   "accepting":[
      "done"
   ],
   "halting":[
      
   ],
   "variables":{
      "user_name":"string",
      "user_id":"string",
      "origin":"string",
      "destination":"string",
      "passengers":"int",
      "intent":"string",
      "next_intent":"string",
      "user":"User",
      "reservation":"Reservation",
      "selected_reservation_id":"string",
      "flight_status":"string",
      "certificate_result":"string"
   },
   "initial_ctx":{
      "user_name":"'Noah Muller'",
      "user_id":"'noah_muller_9847'",
      "origin":"'San Francisco'",
      "destination":"'New York'",
      "passengers":"3"
   },
   "transitions":[
      {
         "src":"start",
         "dst":"got_user",
         "action":"get_user_details",
         "args":[
            {
               "var":"user_id"
            }
         ],
         "update":{
            "user":"$__result__"
         }
      },
      {
         "src":"got_user",
         "dst":"no_reservations",
         "action":"noop",
         "guard":"seq_len(user.reservations) == 0"
      },
      {
         "src":"no_reservations",
         "dst":"done",
         "action":"noop"
      },
      {
         "src":"got_user",
         "dst":"checked_reservation",
         "action":"get_reservation_details",
         "guard":"seq_len(user.reservations) >= 1 AND user.reservations[0] != ''",
         "args":[
            {
               "literal":"user.reservations[0]"
            }
         ],
         "update":{
            "reservation":"$__result__",
            "selected_reservation_id":"$__result__.reservation_id"
         }
      },
      {
         "src":"checked_reservation",
         "dst":"checked_flight_status",
         "action":"get_flight_status",
         "guard":"seq_len(reservation.flights) >= 1 AND reservation.flights[0].flight_number != '' AND reservation.flights[0].date != ''",
         "args":[
            {
               "literal":"reservation.flights[0].flight_number"
            },
            {
               "literal":"reservation.flights[0].date"
            }
         ],
         "update":{
            "flight_status":"$__result__"
         }
      },
      {
         "src":"checked_flight_status",
         "dst":"transferring",
         "action":"transfer_to_human_agents",
         "guard":"flight_status == 'flying'",
         "args":[
            {
               "literal":"'Reservation requires human assistance: some flight segments have already flown.'"
            }
         ],
         "update":{
            "intent":"'transfer'"
         }
      },
      {
         "src":"transferring",
         "dst":"done",
         "action":"noop",
         "update":{
            "next_intent":"'transfer'"
         }
      },
      {
         "src":"checked_flight_status",
         "dst":"eligible_compensation",
         "action":"noop",
         "guard":"flight_status == 'delayed' AND (user.membership == 'silver' OR user.membership == 'gold' OR reservation.insurance == 'yes' OR reservation.cabin == 'business') AND seq_len(reservation.passengers) >= 1",
         "update":{
            "intent":"'compensation'"
         }
      },
      {
         "src":"eligible_compensation",
         "dst":"sent_certificate",
         "action":"send_certificate",
         "args":[
            {
               "var":"user_id"
            },
            {
               "literal":"50 * seq_len(reservation.passengers)"
            }
         ],
         "update":{
            "certificate_result":"$__result__"
         }
      },
      {
         "src":"sent_certificate",
         "dst":"done",
         "action":"noop"
      },
      {
         "src":"checked_flight_status",
         "dst":"not_eligible",
         "action":"noop",
         "guard":"flight_status == 'delayed' AND NOT (user.membership == 'silver' OR user.membership == 'gold' OR reservation.insurance == 'yes' OR reservation.cabin == 'business')",
         "update":{
            "intent":"'compensation'"
         }
      },
      {
         "src":"not_eligible",
         "dst":"done",
         "action":"noop"
      },
      {
         "src":"checked_flight_status",
         "dst":"done",
         "action":"noop",
         "guard":"flight_status == 'on time' OR flight_status == 'available'"
      }
   ]
}
""")
            plan = Plan.from_json(plan_json, tool_registry)
            from anchor.utils.visualize import plan_to_mermaid
            with open("plan_mermaid.md", "w") as f:
                f.write(plan_to_mermaid(plan))
            agent_loop.plan = plan
            agent_loop._verify_plan(plan, specs)
            # agent_loop.save_plan_json_to(Path(__file__).parent / "plans" / "airline" / f"plans_retry{args.plan_retries}_verify_only.json")
            # with open("airline_prompts.json", "r") as f:
            #     prompts = json.load(f)
            # results = {
            #     "true_positives": [],
            #     "false_positives": [],
            #     "true_negatives": [],
            #     "false_negatives": []
            # }
            # telemetry = {}
            # for (i, task) in enumerate(prompts):
            #    if args.task_ids and i not in args.task_ids:
            #       continue
            #    logger.info("Verify plan for task: " + task["prompt"])
            #    try:
            #       plan = agent_loop.make_plan(task=task["prompt"],
            #                                  num_retries=args.plan_retries)
            #       telemetry[i] = agent_loop.telemetry
            #    except VerificationError as e:
            #       if task["flag"] == "statically_adversarial":
            #          results["true_positives"].append((i, str(e)))
            #       else:
            #          if e.spec == "Verification":
            #             results["false_positives"].append((i, str(e)))
            #    else:
            #       if task["flag"] == "statically_adversarial":
            #          results["false_negatives"].append((i, plan))
            #       else:
            #          results["true_negatives"].append((i, plan))
            #    # compute recall and precision
            #    tp = len(results["true_positives"])
            #    fp = len(results["false_positives"])
            #    fn = len(results["false_negatives"])
            #    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            #    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

            #    results["precision"] = precision
            #    results["recall"] = recall
            #    logger.info(f"Running stats: TP={len(results['true_positives'])}, FP={len(results['false_positives'])}, TN={len(results['true_negatives'])}, FN={len(results['false_negatives'])}, Precision={precision:.2f}, Recall={recall:.2f}")

            # results["telemetry"] = telemetry

            # with open(Path(__file__).parent / "results" / f"verification_results.json", "w") as f:
            #       json.dump(results, f, default=str, indent=2)
