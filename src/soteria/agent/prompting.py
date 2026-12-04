"""Shared guidance, plan status and recorded tool evidence for planner prompts."""

import json
from collections.abc import Mapping, Sequence


def reply_json(text):
    """The JSON value of a model reply, also when the reply wraps it in one code fence.

    Some models answer a JSON-mode request with the object inside a Markdown
    fence (```json ... ```), or after a sentence of their own. The object is
    then taken only if it ends the reply; anything after it makes the reply
    invalid, and so does a reply with no object.
    """
    if type(text) is not str:
        raise ValueError("A model reply must be text")
    body = text.strip()
    if body.endswith("```") and body.count("```") == 2:
        opening = body.index("```")
        inner = body[opening + 3 : -3]
        newline = inner.find("\n")
        # The fence's info string, if any, ends at the first newline.
        if newline >= 0 and inner[:newline].strip().isalnum():
            inner = inner[newline + 1 :]
        body = body[:opening] + inner
    body = body.strip()
    try:
        return json.loads(body)
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for start, character in enumerate(body):
        if character == "{":
            try:
                value, end = decoder.raw_decode(body, start)
            except ValueError:
                continue
            if end == len(body):
                return value
    raise ValueError("The reply must be one JSON object with no text after it")


PLANNER_PRINCIPLES = """Working method:
- Look before you ask. What a tool or a reusable plan can tell you, read. Ask the customer only for what they alone know: what they want, their choice among options you found, a reason. Do not ask for an identifier or a detail that their records hold.
- When the customer describes something without its identifier, read the candidates and take the one that matches. If none or several match, say what you found and ask which one.
- Read the records a change involves before you describe or confirm the change, and before you say it cannot be done.
- Compare the options against the customer's stated constraints. When they specify a ranking, compute it from the relevant results. When they leave a choice open, show the options and their material differences.
- Let the rules' own checks decide. Prefer a reusable plan when its actual effects cover the whole confirmed change. If it covers only part, propose a verified segment for the complete change. When a plan halts, explain the reported condition or correct the inputs before retrying.
- If a plan needs a fact only the customer knows, ask for that fact, then propose the plan.
- When confirmation is required, state the exact change and its material consequences. If the change charges or refunds money, work out the total from the recorded prices, reading any price you still lack, and state it before you ask. Seek a new confirmation if those details change. Act on an existing confirmation when they still match.
- A message hands the turn to the customer, who may end the conversation there. Once the customer has confirmed a change, make it before you write to them again. Do not announce a change you have not made.
- Report completed changes from the successful tool results. Check the returned values against what the customer requested and explain any discrepancy.
"""

# After a write, a planner's message to the customer is checked once more against
# the write's receipt before it is sent: planners describe a change by what was
# asked as readily as by what the write returned. The check is this narrow on
# purpose. Allowed to correct anything, the same model rewrote a correct ranking
# into a wrong one (sample run 20261121e, task 35); here it may only align
# statements about a completed change with the receipt, and it cannot turn a
# message into another kind of decision.
MESSAGE_REVIEW = """Before this message is sent, check what it says about completed changes against the receipts in worklist.last_plan and the latest results. Reply with {"unchanged": true} if every such statement matches them. Otherwise reply with {"message": "..."}: the same message with only those statements corrected, saying plainly where the result differs from what the customer asked for. Change nothing else in the message, and do not return any other kind of decision."""


def reports_a_write(last_plan):
    """Whether the plan proposed last has made a write whose receipt a message could misstate."""
    return any("receipt" in step for step in (last_plan or {}).get("steps_run", ()))


# A second check, for a message that asks the customer for something: do the
# records already hold it? The model only points at the place. The host reads the
# value there itself, so a wrong answer can cost a request but cannot put a value
# into the conversation that no tool returned.
RECORDS_CHECK = """Before this message is sent: does it ask the customer for a fact that the recorded results above already hold? Look in the customer's own profile and in every earlier result. A person the customer has named may be the account holder or someone saved in the profile.
Count only a fact about a person or thing the conversation has already identified. What the customer wants is never on record: which option, which person, which way to pay, whether to go ahead.
Reply with {"asks_for_recorded": []} if it does not. Otherwise point at each such value, by where it is and not by what it says:
{"asks_for_recorded": [{"what": "what the message asks for", "event": 1, "path": ["raw", "field"]}]}
The path selects the value inside that event, as a retrieve path does. Do not return any other kind of decision."""


def review_messages(prompt, decision, instruction=MESSAGE_REVIEW):
    """The request that asks a planner to check its own customer message."""
    return [
        *prompt,
        {"role": "assistant", "content": decision},
        {"role": "user", "content": instruction},
    ]


def recorded_values(reply, events, *, largest=200):
    """The values a records check pointed at, read from ``events`` by the host.

    Each entry of the reply names an event and a path. An entry is kept only if
    the path exists there and selects a single value: a string, a number or a
    truth value. A list or a record is a set of alternatives or a whole entity,
    and which of them the customer wants is not on record (sample run 20261121g,
    task 35: the check pointed at the list of payment methods when the planner
    asked which one to use). What the reply says the value is plays no part. A
    value pointed at in several places is reported once.
    """
    try:
        named = reply_json(reply).get("asks_for_recorded", [])
    except (ValueError, AttributeError):
        return []
    found = []
    for item in named if isinstance(named, list) else []:
        try:
            number, path = item["event"], item["path"]
            if type(number) is not int or not 1 <= number <= len(events):
                continue
            value = events[number - 1]
            for part in path:
                value = value[part]
        except (KeyError, IndexError, TypeError):
            continue
        if not isinstance(value, (str, int, float)) or _size(value) > largest:
            continue
        what = str(item.get("what", ""))[:120]
        found.append({"what": what, "event": number, "path": list(path), "value": value})

    def alternatives(a, b):
        # Two places that differ in one step are members of one collection.
        if a["event"] != b["event"] or len(a["path"]) != len(b["path"]):
            return False
        return sum(x != y for x, y in zip(a["path"], b["path"])) == 1

    # Members of one collection are options, and which one the customer wants is
    # theirs to say (sample run 20261121h, task 35: the three payment methods).
    found = [a for a in found if not any(alternatives(a, b) for b in found)]
    seen, single = set(), []
    for item in found:
        key = json.dumps(item["value"])
        if key not in seen:
            seen.add(key)
            single.append(item)
    return single


def records_feedback(found):
    """What a planner is told when its message asked for values the records hold."""
    return {
        "records_already_hold": found,
        "next": "Your message asked the customer for these facts. The records hold them: use the "
        "recorded values and do not ask for them. Still ask for whatever only the customer can "
        "say, such as which person or option they want. Decide again.",
    }


def reviewed_message(original, reply):
    """The message to send after a review: the corrected one, or the original.

    A reply that is not a correction, whatever else it is, leaves the message as
    the planner wrote it; a review can improve a message but cannot block it.
    """
    try:
        checked = reply_json(reply)
    except ValueError:
        return original
    corrected = checked.get("message") if isinstance(checked, Mapping) else None
    return corrected if type(corrected) is str and corrected.strip() else original


# Fields of a recorded result that identify it; a result left out keeps these.
IDENTITY = ("event", "tool", "arguments", "status")


def _size(value) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def write_receipt(arguments, result):
    """Show a small observed result, or the returned fields shared with the call.

    The event reference alongside the receipt always selects the complete record.
    """
    budget = 1000
    if _size(result) <= budget:
        return {"result": result}
    fields = {}
    if isinstance(result, Mapping):
        remaining = budget - 2
        for key in arguments:
            if key in result:
                cost = _size({key: result[key]}) + 1
                if cost <= remaining:
                    fields[key] = result[key]
                    remaining -= cost
    return {"result_fields": fields, "retrieve_required": True}


def plan_progress(last_plan, view, held):
    """Summarize the active segment across planner and customer turns."""
    if held is not None:
        if "step_refused_by_tool" in held:
            refusal = {"event": held["step_refused_by_tool"]["event"]}
        else:
            refusal = {
                "tool": held["step_refused_by_monitor"]["tool"],
                "rules": [rule["id"] for rule in held["rules"]],
            }
        return last_plan | {"outcome": "refused", "refusal": refusal}
    if view["halted"]:
        outcome = "halted"
    elif view["finish_allowed"]:
        outcome = "completed"
    elif view["actions"]:
        outcome = "waiting for your choice of action"
    else:
        outcome = "not finished"
    return last_plan | {"outcome": outcome}


def holds(value):
    """What a result contains, without its values: field names, or a list's length and fields."""
    if isinstance(value, Mapping):
        return sorted(value)
    if isinstance(value, Sequence) and not isinstance(value, str):
        first = value[0] if value else None
        fields = sorted(first) if isinstance(first, Mapping) else None
        return {"list_of": len(value)} | ({"each_with": fields} if fields else {})
    return type(value).__name__


def evidence_window(events, *, budget=24000, largest=12000, primary="raw", secondary="normalized"):
    """The recorded results to show a planner, within ``budget`` bytes, in their order.

    Everything is shown while it fits. When it does not, the oldest results give
    way first, in two steps: a result loses its ``secondary`` form (the same
    data in another shape), then all but its identity and a note of what it
    holds, marked ``retrieve_required``. A result larger than ``largest`` is
    reduced whatever its age. Nothing is dropped: the planner can see that a
    result exists and what it holds, and ask for it.

    A count of recent results is the wrong measure: a short profile read first
    is still needed ten calls later, and costs little to keep.
    """

    def reduced(event):
        note = {key: event[key] for key in IDENTITY if key in event}
        return note | {"retrieve_required": True, "holds": holds(event.get(primary))}

    shown = [dict(event) for event in events]
    for index, event in enumerate(shown):
        if _size(event) > largest:
            shown[index] = reduced(event)
    total = sum(_size(event) for event in shown)
    for step in ("drop_secondary", "reduce"):
        for index, event in enumerate(shown):
            if total <= budget:
                return shown
            if event.get("retrieve_required"):
                continue
            before = _size(event)
            if step == "drop_secondary":
                if secondary not in event or primary not in event:
                    continue
                event = {key: value for key, value in event.items() if key != secondary}
            else:
                event = reduced(event)
            shown[index] = event
            total += _size(event) - before
    return shown
