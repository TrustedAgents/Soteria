"""Native τ² agent with verified plan segments and automatic deterministic steps."""

import json
from dataclasses import dataclass, field

from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.language.values import thaw

from .bridge import Bridge
from .catalog import TOOL_LIST
from .normalization import decode_response
from .plans import INSPECT_SOURCE, SEARCH_SOURCE
from .policies import POLICIES


def compact_type(typ):
    if isinstance(typ, Primitive):
        return typ.value
    if isinstance(typ, SequenceType):
        return [compact_type(typ.element)]
    if isinstance(typ, RecordType):
        return {k: compact_type(v) for k, v in typ.fields}
    raise TypeError(typ)


INSTRUCTIONS = """You are the airline customer service agent. Follow the airline policy, help the user, and obtain explicit confirmation of the exact changes before proposing write operations. The formal rules below cover only some of the policy; a proof does not establish user consent or insurance reasons.
Return one JSON object, using exactly one of these forms:
{"message":"text to the customer"}
{"plan_source":"def run() -> bool:\\n    r = tool(\"airline.get_user_details\", user_id=\"...\")\\n    return True\\n"}
{"plan_id":"airline.inspect_reservation","bindings":{"reservation_id":"..."}}
{"plan_id":"airline.search_route","bindings":{"origin":"...","destination":"...","date":"..."}}
{"action_id":"an ID from current actions"}
{"retrieve":{"event":1,"path":[],"offset":0,"limit":5}}

Plans are bounded restricted Python syntax, parsed as a typed plan, never executed as Python. Use a zero-argument function returning bool, tool("airline.NAME", named_arguments...), literal lists/dicts, variables, record field access, if/elif/else, comparisons, len(), all()/any()/count() generator predicates, and return True. No imports, arbitrary calls, while, mutation, or string interpolation. At most eight action sites. Reference normalized result fields (schemas below), not raw native result fields. Plans may also use invoke("airline.inspect_reservation", reservation_id=...) or invoke("airline.search_route", origin=..., destination=..., date=...). All possible paths must meet contracts and formal policies; guard unknown results or end the segment to inspect observations before planning further. Do not assert an unknown fact to force a proof.

The host verifies every segment with Dafny, installs only proved plans, and automatically executes each uniquely enabled step once. Multiple enabled actions require action_id selection. The full session history survives segment changes. Use several useful steps per segment where their arguments and safety are known; avoid repeated model calls just to execute known steps. Propose only actions authorized by the user's current request/confirmation. When the segment completes, communicate or plan the next segment.

Tool parameters use native dollars, not cents. Normalized user balances are integer cents. The hours_difference native response is hours, but its NORMALIZED plan result is integer seconds. The fixed benchmark clock is 2024-05-15T15:00:00. A failed write stops execution for reconciliation. Refresh reservation observations after modifications and user profiles after balance-changing writes. Do not infer payment source from the payment ID.

Tool evidence is retained in full. The prompt includes raw and normalized results for the four most recent tools and small older results, with bounded size. Older or large results have an explicit event reference. Retrieve selects a path into an event {tool, arguments, raw, normalized, status}, then an optional record/list/string page. Omit offset and limit to retrieve a whole value. This retrieval is local and does not call an airline tool. Never treat omitted evidence as absent or invent its values.
"""


@dataclass
class State:
    conversation: list = field(default_factory=list)
    events: list = field(default_factory=list)
    retrieved: list = field(default_factory=list)


class Agent(HalfDuplexAgent):
    def __init__(self, *, tools, domain_policy, engine, transport, save, repair_limit=8):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.bridge = Bridge(engine, save)
        self.transport, self.save, self.repair_limit = transport, save, repair_limit
        self.state = None
        schemas = [
            dict(
                tool=t.id,
                parameters=compact_type(t.parameters),
                result=compact_type(t.result),
                description=t.description,
            )
            for t in TOOL_LIST
        ]
        self.system = (
            INSTRUCTIONS + "\n<airline_policy>\n" + domain_policy + "\n</airline_policy>\n"
        )
        self.system += "\nFormal rules:\n" + "\n".join(p.id + ": " + p.rule for p in POLICIES)
        self.system += "\nNormalized tool schemas:\n" + json.dumps(schemas, separators=(",", ":"))
        self.system += "\nReusable plans:\n" + INSPECT_SOURCE + SEARCH_SOURCE

    def get_init_state(self, message_history=None):
        self.state = State()
        for message in message_history or []:
            if not isinstance(message, (AssistantMessage, UserMessage)) or message.tool_calls:
                raise ValueError("Initial tool histories require an explicit evidence import")
            item = dict(role=message.role, content=message.content)
            self.state.conversation.append(item)
            self.save("conversation", item)
        return self.state

    def receive(self, message, state):
        if isinstance(message, MultiToolMessage):
            for item in message.tool_messages:
                self.receive(item, state)
        elif isinstance(message, ToolMessage):
            pending = self.bridge.pending
            if pending is None or pending.request.id != message.id:
                raise ValueError("Uncorrelated native tool response")
            raw = decode_response(
                pending.request.tool.removeprefix("airline."), message.content, error=message.error
            )
            # Keep the native reply even when normalization fails or effects are
            # uncertain; bridge.observe persists its event before raising.
            item = dict(
                event=len(state.events) + 1,
                tool=pending.request.tool,
                arguments=thaw(pending.request.arguments),
                raw=raw,
                normalized=None,
                status="pending",
            )
            state.events.append(item)
            try:
                event = self.bridge.observe(message.id, raw, error=message.error)
                item.update(
                    normalized=thaw(event.outcome.result), status=event.outcome.status.value
                )
            finally:
                self.save("agent_evidence", item)
        elif isinstance(message, UserMessage):
            state.conversation.append(dict(role="user", content=message.content))
            self.save("conversation", state.conversation[-1])
        else:
            raise ValueError("Unsupported native agent input")

    def prompt(self, state, view, feedback):
        evidence = []
        for index, event in enumerate(state.events):
            size = len(json.dumps(event))
            if (index >= len(state.events) - 4 and size <= 12000) or size <= 512:
                evidence.append(event)
            else:
                evidence.append(
                    {k: event[k] for k in ("event", "tool", "arguments", "status")}
                    | {"retrieve_required": True}
                )
        payload = dict(
            conversation=state.conversation,
            evidence=evidence,
            worklist={
                k: view[k] for k in ("coverage", "actions", "finish_allowed", "checks", "issue")
            },
            feedback=feedback,
            retrieved_evidence=state.retrieved,
        )
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
        ]

    def retrieve(self, selection, state):
        number = selection["event"]
        if type(number) is not int or not 1 <= number <= len(state.events):
            raise ValueError("Unknown evidence event")
        value = state.events[number - 1]
        for part in selection.get("path", []):
            value = value[part]
        if "offset" in selection or "limit" in selection:
            start, size = selection.get("offset", 0), selection.get("limit", 5)
            if type(start) is not int or type(size) is not int or start < 0 or not 1 <= size <= 100:
                raise ValueError("Invalid retrieval page")
            if not isinstance(value, (dict, list, str)):
                if start == 0:
                    return {"value": value, "complete": True}
                raise ValueError("A scalar has no nonzero page offset")
            page = (
                dict(list(value.items())[start : start + size])
                if isinstance(value, dict)
                else value[start : start + size]
            )
            value = dict(
                value=page,
                total=len(value),
                next_offset=start + size if start + size < len(value) else None,
            )
        if len(json.dumps(value)) > 12000:
            return dict(retrieve_required=True, message="Select a narrower path or smaller page")
        return value

    def dispatch(self, action_id):
        request = self.bridge.dispatch(action_id)
        return AssistantMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id=request.id,
                    name=request.tool.removeprefix("airline."),
                    arguments=thaw(request.arguments),
                )
            ],
        )

    def generate_next_message(self, message, state):
        self.receive(message, state)
        feedback = None
        rejected = set()
        for _ in range(self.repair_limit + 1):
            view = self.bridge.view()
            if len(view["actions"]) == 1:
                return self.dispatch(view["actions"][0]["id"]), state
            response = self.transport.complete(
                self.prompt(state, view, feedback), actor="agent", json_mode=True
            )
            try:
                choice = json.loads(response["choices"][0]["message"]["content"])
                if not isinstance(choice, dict):
                    raise ValueError("Expected a JSON object")
                keys = set(choice)
                if keys == {"message"}:
                    if view["actions"]:
                        raise ValueError("Select a current action or replace the active plan")
                    if type(choice["message"]) is not str or not choice["message"].strip():
                        raise ValueError("Customer message must be nonempty text")
                    state.conversation.append(dict(role="assistant", content=choice["message"]))
                    self.save("conversation", state.conversation[-1])
                    return AssistantMessage(role="assistant", content=choice["message"]), state
                if keys == {"plan_source"}:
                    feedback = self.bridge.propose(source=choice["plan_source"])
                elif keys == {"plan_id", "bindings"}:
                    feedback = self.bridge.propose(
                        plan_id=choice["plan_id"], bindings=choice["bindings"]
                    )
                elif keys == {"action_id"}:
                    return self.dispatch(choice["action_id"]), state
                elif keys == {"retrieve"}:
                    retrieved = {
                        "selection": choice["retrieve"],
                        "value": self.retrieve(choice["retrieve"], state),
                    }
                    state.retrieved.append(retrieved)
                    while len(state.retrieved) > 4 or len(json.dumps(state.retrieved)) > 16000:
                        state.retrieved.pop(0)
                    feedback = {"retrieved": retrieved}
                else:
                    raise ValueError("Use one documented decision form")
            except (ValueError, TypeError, KeyError, StopIteration) as exc:
                feedback = {"error": f"{type(exc).__name__}: {exc}"}
                self.save("decision_error", feedback)
                signature = response["choices"][0]["message"]["content"]
                if signature in rejected:
                    raise RuntimeError("Repeated identical invalid model decision") from exc
                rejected.add(signature)
        # A plan proved on the final repair attempt still gets its authorized
        # next step; accepting the repair must not silently discard its worklist.
        view = self.bridge.view()
        if len(view["actions"]) == 1:
            return self.dispatch(view["actions"][0]["id"]), state
        raise RuntimeError("Plan repair/retrieval limit reached")

    def stop(self, message=None, state=None):
        if (
            state is not None
            and self.bridge.pending
            and isinstance(message, (ToolMessage, MultiToolMessage))
        ):
            self.receive(message, state)
        self.bridge.checkpoint()
