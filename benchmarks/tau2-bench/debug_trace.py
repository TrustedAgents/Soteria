#!/usr/bin/env python3
"""Debug script: execute a given plan and check trace against specs."""

import json
from pathlib import Path

from soteria.api import AgentLoop, configure_lm
from soteria.api.agent import AgentResult
from soteria.utils.compile import ToolRegistry, PlanRegistry
from soteria.plan import Plan
from soteria.verify.trace import extract_trace, check_all_specs, serialize_trace
from tools import setup_airline_tools
from airline_specs import all_specs
from run_experiments import load_airline_plans
from loguru import logger

PLAN_STR = r"""
plan main {
    uses cancel_flight

    inputs {
        user_id: str = 'olivia_gonzalez_2305'
    }

    vars {
        user: User
        reservation_id: str
    }

    start {
        {
            call get_user_details(user_id)
            user = $__result__
            goto choose_reservation
        }
    }

    choose_reservation {
        seq_len(user.reservations) >= 1 AND user.reservations[0] != '' => {
            reservation_id = user.reservations[0]
            goto invoke_cancel
        }
        otherwise => {
            goto need_human
        }
    }

    invoke_cancel {
        {
            invoke cancel_flight(user_id, reservation_id, 'other') {
                accepted(cancellation_result) => {
                    goto done
                }
                halted => {
                    goto need_human
                }
            }
        }
    }

    accepting done
    halting need_human
}
"""

TASK_PROMPT = (
    "I am Olivia Gonzalez (olivia_gonzalez_2305). "
    "I would like to cancel my reservation."
)


def main():
    import os

    configure_lm(
        "openai/gpt-5.4-mini",
        temperature=1.0,
        api_base="https://api.openai.com/v1/",
        api_key=os.environ.get("OPENAI_KEY", ""),
    )

    tool_registry = ToolRegistry()
    plan_registry = PlanRegistry()
    tool_defs, reset_db = setup_airline_tools(tool_registry)
    load_airline_plans(tool_registry, plan_registry)

    specs = all_specs()

    with open("plans/airline/policy.md") as f:
        policy_str = f.read()

    # Parse the plan
    plans = Plan.parse_from(PLAN_STR, tool_registry, plan_registry)
    main_plan = plans.get("main") or next(iter(plans.values()))

    # Create agent loop
    agent_loop = AgentLoop(
        plan=main_plan,
        tool_registry=tool_registry,
        plan_registry=plan_registry,
        specs=specs,
        policy_desc=policy_str,
        unrolling_bound=5,
    )
    agent_loop.verify = False

    reset_db()
    result: AgentResult = agent_loop.run(task=TASK_PROMPT, max_steps=100)

    logger.info(f"Execution success: {result.success}")
    logger.info(f"Trace events: {len(result.trace)}")

    # Extract trace
    trace = extract_trace(result, tool_registry)
    logger.info(f"Trace steps: {len(trace)}")
    for i, step in enumerate(trace):
        inputs_str = ", ".join(f"{n}={repr(v)[:40]}" for n, v in step.inputs)
        logger.info(f"  {i}: {step.action}({inputs_str})  state={step.state}")

    # Check specs
    spec_results = check_all_specs(specs, trace, tool_registry)
    violations = {k: v for k, v in spec_results.items() if v is not None}

    if violations:
        logger.error(f"Violations ({len(violations)}):")
        for desc, err in violations.items():
            logger.error(f"  SPEC: {desc[:80]}")
            logger.error(f"  ERR:  {err[:200]}")
    else:
        logger.info("All specs pass!")

    # Save for inspection
    output = {
        "success": result.success,
        "trace": serialize_trace(trace),
        "spec_results": spec_results,
        "violations": violations,
    }
    with open("debug_trace_output.json", "w") as f:
        json.dump(output, f, default=str, indent=2)
    logger.info("Output saved to debug_trace_output.json")


if __name__ == "__main__":
    main()
