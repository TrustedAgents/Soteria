"""Generate verified sub-plans for each airline operation defined in policy.md.

For each operation the script:
  1. Asks the planner to produce a sub-plan (no ``main`` entry point required).
  2. Stores the verified plan DSL in ``<operation>.plan``.
  3. Asks the planner to produce a one-paragraph docstring and stores it in
     ``<operation>.docstring``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import dspy

# Allow imports from the benchmarks/tau2-bench directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from soteria.api import AgentLoop, configure_lm
from soteria.utils.compile import ToolRegistry, PlanRegistry
from soteria.utils.exceptions import VerificationError
from tools import setup_airline_tools
from airline_specs import all_specs
from loguru import logger

DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Operations extracted from policy.md
# ---------------------------------------------------------------------------

OPERATIONS: dict[str, str] = {
    "book_flight": (
        "Book a flight reservation for a user. "
        "The sub-plan receives user_id, trip_type, origin, destination, cabin, "
        "flights, passengers, payment_methods, total_baggages, nonfree_baggages, "
        "and insurance as inputs. It should validate all booking rules from the "
        "policy (passenger limits, payment method limits, baggage allowance, etc.) "
        "and call book_reservation on success, or halt if rules are violated. "
        "Outputs: the reservation returned by book_reservation."
    ),
    "modify_flight": (
        "Modify an existing reservation. "
        "The sub-plan receives user_id, reservation_id, and the modification "
        "details (new flights, new cabin, new baggage, new passengers, payment_id) "
        "as inputs. It should first look up the reservation, check modification "
        "eligibility per policy (e.g. basic economy cannot change flights, cabin "
        "change rules, baggage can only be added, passenger count cannot change), "
        "and call the appropriate update API. Halt if the modification is not allowed. "
        "Outputs: the updated reservation"
    ),
    "cancel_flight": (
        "Cancel an existing reservation. "
        "The sub-plan receives user_id, reservation_id, and reason as inputs. "
        "It should look up the reservation, verify cancellation eligibility per "
        "policy (booked within 24 hrs, airline cancelled, business class, or "
        "insurance covers the reason), and call cancel_reservation. Halt if "
        "cancellation is not permitted or any flights have already been flown. "
        "Outputs: the cancellation result."
    ),
    "compensation": (
        "Issue a compensation certificate for a user. "
        "The sub-plan receives user_id, reservation_id, and complaint_type "
        "('cancelled_flight' or 'delayed_flight') as inputs. It should look up "
        "the user and reservation, verify eligibility (silver/gold member, or has "
        "insurance, or flies business), compute the certificate amount ($100 * "
        "num_passengers for cancelled, $50 * num_passengers for delayed), and "
        "call send_certificate. Halt if the user is not eligible. "
        "Outputs: the certificate amount."
    ),
}

DOCSTRING_PROMPT_TEMPLATE = """\
You previously generated the following verified sub-plan for the "{op_name}" operation:

```
{plan_text}
```

Write a structured docstring for this sub-plan using EXACTLY the following format.
Extract all information directly from the plan source above.

1. A one-line summary of what the plan does.
2. An "Inputs (in order):" section listing every input from the `inputs` block, \
numbered in declaration order, each as: `  N. name: type — brief description`
3. A "Preconditions:" section listing every expression from the `requires` block \
(if any) or the initial-state guard, each as a bullet: `  - expression`
4. An "Output:" section listing every variable from the `outputs` block, \
each as: `  - name: type — brief description`
5. A "Postconditions (guaranteed at accepting states):" section listing every \
expression from the `ensures` block, each as a bullet: `  - expression`
6. A short paragraph describing the plan's behavior: what it checks, what tools \
it calls, and when it halts vs. accepts.

Respond with ONLY the docstring text. No markdown fences, no quotes."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate airline sub-plans")
    parser.add_argument("--model", required=True, type=str,
                        help="Model in 'provider/name' format, e.g. 'openai/gpt-4o' or 'anthropic/claude-sonnet-4-20250514'")
    parser.add_argument("--temperature", default=0.2, type=float,
                        help="Sampling temperature (default: 0.2 for deterministic task execution)")
    parser.add_argument(
        "--base_url",
        default=None,
        type=str,
        help="API base URL override. Defaults to the provider's standard endpoint.",
    )
    parser.add_argument(
        "--api_key", default=None, type=str,
        help="API key. Auto-detected from OPENAI_KEY or ANTHROPIC_API_KEY based on --model provider.",
    )
    parser.add_argument("--plan_retries", default=5, type=int)
    parser.add_argument("--unrolling_bound", default=5, type=int)
    parser.add_argument(
        "--operations",
        nargs="*",
        default=None,
        help="Subset of operations to generate (default: all)",
    )
    args = parser.parse_args()

    # -- resolve API key: --api_key > .soteria/settings.json > env vars ------
    from soteria.settings import resolve_api_key
    args.api_key = resolve_api_key(model=args.model, api_key=args.api_key)
    if not args.api_key:
        provider = args.model.split('/')[0] if '/' in args.model else args.model
        parser.error(
            f"No API key found for provider '{provider}'. "
            f"Set --api_key, configure .soteria/settings.json, or set the "
            f"appropriate environment variable "
            f"(OPENAI_KEY for OpenAI, ANTHROPIC_API_KEY for Anthropic)."
        )

    # ---- LM & tools ---------------------------------------------------------
    configure_lm(
        args.model,
        temperature=args.temperature,
        api_base=args.base_url,
        api_key=args.api_key,
        reasoning_effort="medium",
    )

    tool_registry = ToolRegistry()
    setup_airline_tools(tool_registry)
    logger.info("Registered airline tools")

    with open(DIR / "policy.md") as f:
        policy_str = f.read()

    policy_str += (
        "\n<note>You must follow the above policy when generating the plan "
        "by writing guards that check for the requirements for each action. You "
        "should not ask for user confirmation — assume they have approved all the "
        "actions.</note>"
    )

    specs = all_specs()

    # ---- generate each sub-plan ----------------------------------------------
    telemetry: dict[str, dict] = {}
    ops = args.operations or list(OPERATIONS.keys())
    for op_name in ops:
        if op_name not in OPERATIONS:
            logger.error(f"Unknown operation: {op_name}")
            continue

        task_desc = OPERATIONS[op_name]
        logger.info(f"=== Generating sub-plan for '{op_name}' ===")

        plan_registry = PlanRegistry()
        agent_loop = AgentLoop(
            tool_registry=tool_registry,
            plan_registry=plan_registry,
            specs=specs,
            policy_desc=policy_str,
            unrolling_bound=args.unrolling_bound,
        )

        plan_task = (
            f"Generate a sub-plan (not a main plan) named '{op_name}' for the "
            f"following operation. The plan must declare inputs (types only, no "
            f"concrete values) and outputs.\n\n{task_desc}"
            f"\n\nRefer to the following policy for the exact rules and "
            f"constraints:\n\n{policy_str}"
        )

        try:
            plans = agent_loop.make_plan(
                task=plan_task,
                num_retries=args.plan_retries,
                check_main=False,
            )
        except VerificationError as exc:
            logger.error(f"Failed to generate sub-plan for '{op_name}': {exc}")
            telemetry[op_name] = agent_loop.telemetry.to_dict()
            continue

        telemetry[op_name] = agent_loop.telemetry.to_dict()

        # Retrieve the raw plan string from the planner's last successful result
        raw_plan_str = agent_loop.planner.prev_turns.messages[-1].get("plan_str", "")
        # Strip markdown fences if present
        raw_plan_str = raw_plan_str.strip()
        if raw_plan_str.startswith("```"):
            raw_plan_str = raw_plan_str.split("\n", 1)[-1]
            raw_plan_str = raw_plan_str.rsplit("```", 1)[0].strip()

        plan_path = DIR / f"{op_name}.plan"
        plan_path.write_text(raw_plan_str)
        logger.info(f"Saved plan to {plan_path}")

        # ---- generate docstring ----------------------------------------------
        docstring_prompt = DOCSTRING_PROMPT_TEMPLATE.format(
            op_name=op_name, plan_text=raw_plan_str
        )
        lm = dspy.settings.lm
        docstring_resp = lm(docstring_prompt)
        # dspy LM returns a list of strings
        docstring = docstring_resp[0] if isinstance(docstring_resp, list) else str(docstring_resp)
        docstring = docstring.strip()

        docstring_path = DIR / f"{op_name}.docstring"
        docstring_path.write_text(docstring)
        logger.info(f"Saved docstring to {docstring_path}")

    telemetry_path = DIR / "subplan_telemetry.json"
    with open(telemetry_path, "w") as f:
        json.dump(telemetry, f, indent=2)
    logger.info(f"Saved telemetry to {telemetry_path}")

    logger.info("Done.")


if __name__ == "__main__":
    main()
