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
        
        specs = [cancel_eligibility()]
        if args.verify_only:
            with open ("plans/airline/policy.md") as f:
                policy_str = f.read()
            policy_str += "\n<note> you must generate variables that denote the intent of the operations. Each intent variable is a string with one of the following values: 'cancellation' | 'booking' | 'modification' | 'compensation' | 'transfer'."
            policy_str += "\n you must follow the above policy when generating the plan by writing guards that checks for the requirements for each action. You should not ask for user confirmation - assume they have approved all the actions.</note>"
            agent_loop = AgentLoop(plan=None, tool_registry=tool_registry, specs=specs, policy_desc=policy_str)
            plan_json = json.loads(
                """
{
  "states": [
    "s0",
    "fetched",
    "got_hours",
    "got_hours_fallback",
    "checked_flown",
    "checked_cancelled",
    "decide",
    "cancelling",
    "done",
    "transferred"
  ],
  "initial_state": "s0",
  "accepting": [
    "done"
  ],
  "halting": [
    "transferred"
  ],
  "variables": {
    "user_id": "string",
    "reservation_id": "string",
    "intent": "string",
    "refund_required": "bool",
    "reservation": "Reservation",
    "reservation_created_at": "string",
    "reservation_flights": "list[ReservationFlight]",
    "reservation_cabin": "string",
    "reservation_insurance": "string",
    "hours_since_booking": "real",
    "no_flown": "bool",
    "no_cancelled": "bool",
    "transfer_id": "string"
  },
  "initial_ctx": {
    "user_id": "'emma_kim_9957'",
    "reservation_id": "'EHGLP3'",
    "refund_required": true
  },
  "transitions": [
    {
      "src": "s0",
      "dst": "fetched",
      "action": "get_reservation_details",
      "args": [
        {
          "var": "reservation_id"
        }
      ],
      "update": {
        "reservation": "$__result__",
        "intent": "'cancellation'",
        "reservation_created_at": "$__result__.created_at",
        "reservation_flights": "$__result__.flights",
        "reservation_cabin": "$__result__.cabin",
        "reservation_insurance": "$__result__.insurance"
      }
    },
    {
      "src": "fetched",
      "dst": "got_hours",
      "action": "hours_difference",
      "guard": "reservation_created_at != ''",
      "args": [
        {
          "var": "reservation_created_at"
        },
        {
          "literal": "'2024-05-15T15:00:00'"
        }
      ],
      "update": {
        "hours_since_booking": "$__result__"
      }
    },
    {
      "src": "fetched",
      "dst": "got_hours_fallback",
      "action": "noop",
      "guard": "reservation_created_at == ''",
      "args": [],
      "update": {
        "hours_since_booking": "10000.0"
      }
    },
    {
      "src": "got_hours",
      "dst": "checked_flown",
      "action": "check_no_flown",
      "guard": "seq_len(reservation_flights) >= 1",
      "args": [
        {
          "var": "reservation_flights"
        }
      ],
      "update": {
        "no_flown": "$__result__"
      }
    },
    {
      "src": "got_hours",
      "dst": "transferred",
      "action": "transfer_to_human_agents",
      "guard": "seq_len(reservation_flights) == 0",
      "args": [
        {
          "literal": "'Reservation EHGLP3 has no flight segments; transfer to human.'"
        }
      ],
      "update": {
        "transfer_id": "$__result__"
      }
    },
    {
      "src": "got_hours_fallback",
      "dst": "checked_flown",
      "action": "check_no_flown",
      "guard": "seq_len(reservation_flights) >= 1",
      "args": [
        {
          "var": "reservation_flights"
        }
      ],
      "update": {
        "no_flown": "$__result__"
      }
    },
    {
      "src": "got_hours_fallback",
      "dst": "transferred",
      "action": "transfer_to_human_agents",
      "guard": "seq_len(reservation_flights) == 0",
      "args": [
        {
          "literal": "'Reservation EHGLP3 has no flight segments; transfer to human.'"
        }
      ],
      "update": {
        "transfer_id": "$__result__"
      }
    },
    {
      "src": "checked_flown",
      "dst": "checked_cancelled",
      "action": "check_no_cancelled",
      "guard": "seq_len(reservation_flights) >= 1",
      "args": [
        {
          "var": "reservation_flights"
        }
      ],
      "update": {
        "no_cancelled": "$__result__"
      }
    },
    {
      "src": "checked_cancelled",
      "dst": "transferred",
      "action": "transfer_to_human_agents",
      "guard": "no_flown == false",
      "args": [
        {
          "literal": "'Reservation EHGLP3 has flown segments; transfer to human for manual handling.'"
        }
      ],
      "update": {
        "transfer_id": "$__result__"
      }
    },
    {
      "src": "checked_cancelled",
      "dst": "decide",
      "action": "noop",
      "guard": "no_flown == true",
      "args": []
    },
    {
      "src": "decide",
      "dst": "cancelling",
      "action": "cancel_reservation",
      "guard": "refund_required == true AND no_flown == true AND (hours_since_booking <= 24 OR no_cancelled == false OR reservation_cabin == 'business' OR reservation_insurance == 'yes')",
      "args": [
        {
          "var": "reservation_id"
        }
      ],
      "update": {
        "reservation": "$__result__"
      }
    },
    {
      "src": "decide",
      "dst": "transferred",
      "action": "transfer_to_human_agents",
      "guard": "NOT (refund_required == true AND no_flown == true AND (hours_since_booking <= 24 OR no_cancelled == false OR reservation_cabin == 'business' OR reservation_insurance == 'yes'))",
      "args": [
        {
          "literal": "'Cancellation likely ineligible for refund per rules and user request; transfer to human for manual resolution.'"
        }
      ],
      "update": {
        "transfer_id": "$__result__"
      }
    },
    {
      "src": "cancelling",
      "dst": "done",
      "action": "noop",
      "args": []
    }
  ]
}
"""
            )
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
