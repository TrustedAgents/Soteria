"""Reading a model's JSON reply, and compact receipts of writes for planner prompts."""

import json
from collections.abc import Mapping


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
