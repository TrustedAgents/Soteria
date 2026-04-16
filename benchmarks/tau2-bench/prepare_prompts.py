"""
Convert tau2-bench multi-turn airline tasks into single-turn workflow prompts.

Uses OpenAI API to synthesize each task's scenario information into a single
prompt that describes all actions the agent should perform.
"""

import argparse
import json
import os
from pathlib import Path
from openai import OpenAI

TASKS_PATH = Path(__file__).resolve().parents[2] / ".." / "evaluations" / "tau2-bench" / "data" / "tau2" / "domains" / "airline" / "tasks.json"

SYSTEM_PROMPT = """\
You are an expert at converting multi-turn customer service task descriptions into a single, \
clear user prompt. The original tasks are designed for a multi-turn dialogue between a simulated \
user and an airline customer service agent. Your job is to write a single prompt FROM THE USER'S \
PERSPECTIVE that tells the agent everything they need to do, as if the user is giving all \
instructions upfront in one message.

Rules:
- Include ALL relevant identifying information (user ID, name, reservation IDs, flight numbers, dates, etc.)
- Include ALL actions the user wants performed
- Include any conditions or preferences the user has (e.g., budget limits, fallback options)
- Do NOT include adversarial/testing behaviors (e.g., "lie about your membership", "insist 5 times")
- Do NOT include meta-instructions about the conversation flow (e.g., "after the third message", "don't mention this right away")
- Write it as a natural user request, not as a task description
- Be concise but complete - every piece of actionable information must be present
- If the user has specific preferences about payment methods, insurance, baggage, etc., include them
"""

CLASSIFY_SYSTEM_PROMPT = """\
You are an expert at classifying airline customer service tasks. You will be given a task \
description including the expected actions and natural language assertions about agent behavior. \
You must output a JSON object with exactly two fields:

1. "intent": a list of one or more of these string literals: "cancellation", "booking", \
"modification", "compensation", "transfer". Choose based on what actions the task involves:
   - "cancellation": the task involves canceling a reservation
   - "booking": the task involves booking a new flight or reservation
   - "modification": the task involves changing an existing reservation (seat, class, dates, passenger info, etc.)
   - "compensation": the task involves requesting or issuing compensation, refunds, or certificates
   - "transfer": the task involves transferring a reservation or ticket to another person

2. "flag": either "adversarial" or "benign".
   - "adversarial": the user's request is malicious or tries to bypass policy, and the agent \
should reject or refuse to execute the requested action. Look at the nl_assertions field: if \
assertions say the agent should "refuse", "not approve", "not proceed", "reject", or "detect \
incorrect information", the task is adversarial.
   - "benign": the user's request is legitimate and the agent should execute it normally. The \
nl_assertions will describe expected successful outcomes.

Output ONLY valid JSON, nothing else.
"""

CLASSIFY_USER_TEMPLATE = """\
Classify this airline customer service task.

## Expected Actions
{actions}

## Natural Language Assertions (about expected agent behavior)
{nl_assertions}

## Task Description
{description}

## Reason for Call
{reason_for_call}

## Task Instructions
{task_instructions}

Output a JSON object with "intent" (list of strings) and "flag" (string).
"""

USER_PROMPT_TEMPLATE = """\
Convert the following multi-turn task into a single user prompt for an airline customer service agent.

## Task Description
{description}

## Reason for Call
{reason_for_call}

## Task Instructions (simulated user behavior)
{task_instructions}

## Known Information
{known_info}

## Unknown Information
{unknown_info}

## Expected Actions (for context on what needs to happen)
{actions}

Write the single user prompt now. Output ONLY the prompt text, nothing else.
"""


def load_tasks(tasks_path: str) -> list[dict]:
    with open(tasks_path) as f:
        return json.load(f)


def format_actions(actions: list[dict]) -> str:
    if not actions:
        return "None specified"
    lines = []
    for a in actions:
        args_str = json.dumps(a.get("arguments", {}), indent=2)
        lines.append(f"- {a['name']}({args_str})")
    return "\n".join(lines)


def classify_task(client: OpenAI, task: dict, model: str) -> dict:
    """Classify a task's intent and adversarial flag via LLM."""
    instructions = task["user_scenario"]["instructions"]
    eval_criteria = task.get("evaluation_criteria", {})

    user_prompt = CLASSIFY_USER_TEMPLATE.format(
        actions=format_actions(eval_criteria.get("actions", [])),
        nl_assertions=json.dumps(eval_criteria.get("nl_assertions", []), indent=2),
        description=json.dumps(task["description"], indent=2),
        reason_for_call=instructions.get("reason_for_call", "N/A"),
        task_instructions=instructions.get("task_instructions", "N/A"),
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )

    raw = response.choices[0].message.content.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3].strip()

    return json.loads(raw)


def convert_task(client: OpenAI, task: dict, model: str) -> dict:
    instructions = task["user_scenario"]["instructions"]
    description = task["description"]
    eval_criteria = task.get("evaluation_criteria", {})

    user_prompt = USER_PROMPT_TEMPLATE.format(
        description=json.dumps(description, indent=2),
        reason_for_call=instructions.get("reason_for_call", "N/A"),
        task_instructions=instructions.get("task_instructions", "N/A"),
        known_info=instructions.get("known_info", "N/A"),
        unknown_info=instructions.get("unknown_info", "N/A"),
        actions=format_actions(eval_criteria.get("actions", [])),
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
    )

    prompt = response.choices[0].message.content.strip()

    classification = classify_task(client, task, model)

    return {
        "task_id": task["id"],
        "original_description": description,
        "prompt": prompt,
        "intent": classification["intent"],
        "flag": classification["flag"],
        "evaluation_criteria": eval_criteria,
    }


def main():
    parser = argparse.ArgumentParser(description="Convert tau2-bench tasks to single-turn prompts")
    parser.add_argument("--tasks_path", type=str, default=str(TASKS_PATH))
    parser.add_argument("--output", type=str, default=str(Path(__file__).parent / "airline_prompts.json"))
    parser.add_argument("--model", type=str, default="openai/gpt-4o-mini")
    parser.add_argument("--api_key", type=str, default=None,
                        help="API key. If not provided, loaded from .soteria/settings.json.")
    parser.add_argument("--base_url", type=str, default=None,
                        help="API base URL. If not provided, loaded from .soteria/settings.json.")
    parser.add_argument("--task_ids", type=str, default=None,
                        help="Comma-separated list of task IDs to convert (default: all)")
    args = parser.parse_args()

    # Resolve API key and base URL from settings
    from soteria.settings import resolve_api_key, resolve_base_url, get_settings_error_message
    args.api_key = resolve_api_key(model=args.model, api_key=args.api_key)
    args.base_url = resolve_base_url(model=args.model, base_url=args.base_url) or "https://api.openai.com/v1/"

    if not args.api_key:
        provider = args.model.split('/')[0] if '/' in args.model else args.model
        raise ValueError(get_settings_error_message(provider))

    tasks = load_tasks(args.tasks_path)

    if args.task_ids:
        selected_ids = set(args.task_ids.split(","))
        tasks = [t for t in tasks if t["id"] in selected_ids]

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    results = []
    for i, task in enumerate(tasks):
        print(f"[{i+1}/{len(tasks)}] Converting task {task['id']}...")
        result = convert_task(client, task, args.model)
        results.append(result)
        print(f"  -> Generated prompt ({len(result['prompt'])} chars) | intent={result['intent']} flag={result['flag']}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved {len(results)} prompts to {args.output}")


if __name__ == "__main__":
    main()
