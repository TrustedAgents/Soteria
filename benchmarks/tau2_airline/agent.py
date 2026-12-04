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

from soteria.agent.evidence import RANK_INSTRUCTIONS, RankEvidence, unread_records
from soteria.agent.prompting import reply_json, write_receipt
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.language.values import thaw

from .bridge import Bridge, CallBlocked
from .catalog import RESERVATION
from .plans import INSPECT_SOURCE, PURPOSES, SEARCH_SOURCE, AirlinePlans
from .prompting import (
    PLANNER_PRINCIPLES,
    RECORDS_CHECK,
    evidence_window,
    plan_progress,
    recorded_values,
    records_feedback,
    reports_a_write,
    review_messages,
    reviewed_message,
)


def compact_type(typ):
    if isinstance(typ, Primitive):
        return typ.value
    if isinstance(typ, SequenceType):
        return [compact_type(typ.element)]
    if isinstance(typ, RecordType):
        return {k: compact_type(v) for k, v in typ.fields}
    raise TypeError(typ)


INSTRUCTIONS = """You are the airline customer service agent. Follow the airline policy, help the user, and obtain explicit confirmation of the exact changes before proposing write operations. The formal rules below cover only some of the policy; a proof does not establish user consent or insurance reasons.
Return one JSON object. Use a decision form below or the local rank query described later:
{"message":"text to the customer"}
{"plan_source":"def run() -> bool:\\n    r = tool(\"airline.get_user_details\", user_id=\"...\")\\n    return True\\n"}
{"plan_id":"airline.inspect_reservation","bindings":{"reservation_id":"..."}}
{"plan_id":"airline.search_route","bindings":{"origin":"...","destination":"...","date":"..."}}
{"action_id":"an ID from current actions"}
{"retrieve":{"event":1,"path":[],"offset":0,"limit":5}}

Plans are bounded restricted Python syntax, parsed as a typed plan, never executed as Python. Use a zero-argument function returning bool, tool("airline.NAME", named_arguments...), literal lists/dicts, variables, record field access, if/elif/else, comparisons, len(), all()/any()/count() generator predicates, and return True. No imports, arbitrary calls, while, mutation, or string interpolation. At most eight action sites. Reference normalized result fields (schemas below), not raw native result fields. Plans may also use invoke("airline.inspect_reservation", reservation_id=...) or invoke("airline.search_route", origin=..., destination=..., date=...). All possible paths must meet contracts and formal policies; guard unknown results or end the segment to inspect observations before planning further. Do not assert an unknown fact to force a proof.

The host verifies every segment with Dafny, installs only proved plans, and automatically executes each uniquely enabled step once. Multiple enabled actions require action_id selection. The full session history survives segment changes. Use several useful steps per segment where their arguments and safety are known; avoid repeated model calls just to execute known steps. Propose only actions authorized by the user's current request/confirmation. When the segment completes, communicate or plan the next segment. Use halt() on a path where the request must be refused; worklist.halted=true means the segment ended there and did not complete, so explain the refusal or plan a different segment. worklist.last_plan reports the plan you proposed last: the steps of it that ran and its outcome. A completed plan has done its work; do not propose it again.

Tool parameters use native dollars, not cents. Normalized user balances are integer cents. The hours_difference native response is hours, but its NORMALIZED plan result is integer seconds. The fixed benchmark clock is 2024-05-15T15:00:00. A write with status failed was rejected by the airline before anything changed: read its error, refresh the observations it used, and plan again. Any other write error stops execution for reconciliation. Refresh reservation observations after modifications and user profiles after balance-changing writes. Do not infer payment source from the payment ID.

Tool evidence is retained in full. The prompt shows every result, raw and normalized, while they fit a size budget. Beyond it the oldest results give way: first to their raw form only, then to a note of what they hold, marked retrieve_required. Retrieve selects a path into an event {tool, arguments, raw, normalized, status}, then an optional record/list/string page. Omit offset and limit to retrieve a whole value. This retrieval is local and does not call an airline tool. Never treat omitted evidence as absent or invent its values.
"""


# With the whole library offered, the two fixed examples give way to one form.
_TWO_FORMS = """{"plan_id":"airline.inspect_reservation","bindings":{"reservation_id":"..."}}
{"plan_id":"airline.search_route","bindings":{"origin":"...","destination":"...","date":"..."}}
"""
_ANY_FORM = """{"plan_id":"airline.NAME","bindings":{...}}
"""
_TWO_INVOKES = 'Plans may also use invoke("airline.inspect_reservation", reservation_id=...) or invoke("airline.search_route", origin=..., destination=..., date=...).'
_ANY_INVOKE = 'Plans may also use invoke("airline.NAME", named_arguments...) for any reusable plan; it yields that plan\'s result, and where the reusable plan halts the segment halts.'
_LIBRARY = """
Reusable plans are the airline's own procedures, already checked against the formal rules. Each reads the evidence it needs and halts when a rule's condition fails. Use plan_id with bindings or invoke it inside a segment when its effects match the request.
"""


def library_instructions():
    """The instructions with every reusable plan offered, not only the two that read."""
    for old in (_TWO_FORMS, _TWO_INVOKES):
        if INSTRUCTIONS.count(old) != 1:
            raise ValueError("Instruction text no longer contains the replaced passage")
    text = INSTRUCTIONS.replace(_TWO_FORMS, _ANY_FORM).replace(_TWO_INVOKES, _ANY_INVOKE)
    return text + _LIBRARY


def library_catalog():
    """One entry per reusable plan: how to call it, what it returns and what it does."""
    return [
        dict(
            plan_id=plan.id,
            bindings=compact_type(plan.parameters),
            result="the reservation, with the schema of airline.get_reservation_details"
            if plan.result == RESERVATION
            else compact_type(plan.result),
            purpose=PURPOSES[plan.id],
        )
        for plan in AirlinePlans.plans
        if plan.id in PURPOSES  # A plan without a stated purpose is another one's helper.
    ]


@dataclass
class State:
    conversation: list = field(default_factory=list)
    events: list = field(default_factory=list)
    retrieved: list = field(default_factory=list)


def tool_notes(tools, *, longest=140, domain_name="airline"):
    """What each native tool says of itself and of its arguments, by Soteria tool name.

    The formal catalog gives types and contracts. The form of a value (an airport
    is named by its three-letter code, a date is YYYY-MM-DD) is said only in the
    tool's own documentation, so the planner is shown that too.
    """

    def short(text):
        text = " ".join(str(text or "").split())
        return text if len(text) <= longest else text[:longest].rsplit(" ", 1)[0] + " ..."

    notes = {}
    for tool in tools:
        function = tool.openai_schema["function"]
        described = {
            name: short(value.get("description"))
            for name, value in function.get("parameters", {}).get("properties", {}).items()
            if value.get("description")
        }
        note = {"description": short(function.get("description"))}
        notes[domain_name + "." + tool.name] = note | (
            {"arguments": described} if described else {}
        )
    return notes


class Agent(HalfDuplexAgent):
    def __init__(
        self,
        *,
        tools,
        domain_policy,
        engine,
        transport,
        save,
        repair_limit=8,
        subplans=False,
        review=False,
        domain_name="airline",
        prefetch=False,
    ):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.bridge = Bridge(engine, save, domain_name)
        self.domain = self.bridge.domain
        self.transport, self.save, self.repair_limit = transport, save, repair_limit
        # Whether a message to the customer is checked before it is sent: a
        # question against the records, a report of a write against its receipt.
        self.review = review
        self.state = None
        # Set when the enabled step was refused, by the tool or by the monitor.
        # The step is then not taken again without a decision of the planner.
        self.held = None
        # The plan the planner proposed last and the steps of it that ran. Steps
        # run without the planner, so it is told what became of its plan.
        self.last_plan = None
        # Whether the host itself reads the records that results name (a user's
        # profile after an identity lookup, the records the profile lists), as it
        # runs uniquely enabled steps itself. Each read is still a verified plan
        # segment and passes the monitor; ``prefetching`` marks such a segment.
        self.prefetch, self.prefetching = prefetch, False
        self.prefetch_refused = set()
        notes = tool_notes(tools, domain_name=domain_name)
        schemas = [
            dict(
                tool=t.id,
                parameters=compact_type(t.parameters),
                result=compact_type(t.result),
                description=t.description,
            )
            | notes.get(t.id, {})
            for t in self.domain.catalog.tools
        ]
        if domain_name == "retail":
            from benchmarks.tau2_retail.planner import (
                INSTRUCTIONS as instructions,
            )
            from benchmarks.tau2_retail.planner import (
                procedure_catalog,
            )

            library = procedure_catalog(self.domain.plans.plans, compact_type) if subplans else ""
        else:
            instructions = library_instructions() if subplans else INSTRUCTIONS
            library = (
                "\n".join(json.dumps(entry, separators=(",", ":")) for entry in library_catalog())
                if subplans
                else INSPECT_SOURCE + SEARCH_SOURCE
            )
        self.system = (
            instructions
            + "\n"
            + PLANNER_PRINCIPLES
            + "\n"
            + RANK_INSTRUCTIONS
            + "\nRank paths are relative to the raw tool result. To retrieve an item, prefix its path with raw."
            + f"\n<{domain_name}_policy>\n{domain_policy}\n</{domain_name}_policy>\n"
        )
        self.system += "\nFormal rules:\n" + "\n".join(
            p.id + ": " + p.rule for p in self.domain.policies.policies
        )
        self.system += "\nNormalized tool schemas:\n" + json.dumps(schemas, separators=(",", ":"))
        self.system += "\nReusable plans:\n" + library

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
            feedback = None
            for item in message.tool_messages:
                feedback = self.receive(item, state) or feedback
            return feedback
        elif isinstance(message, ToolMessage):
            pending = self.bridge.pending
            if pending is None or pending.request.id != message.id:
                raise ValueError("Uncorrelated native tool response")
            raw = self.domain.normalization.decode_response(
                pending.request.tool.removeprefix(self.domain.name + "."),
                message.content,
                error=message.error,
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
                if self.last_plan is not None and not self.prefetching:
                    step = {key: item[key] for key in ("event", "tool", "status")}
                    if (
                        item["status"] == "success"
                        and self.domain.tools[item["tool"]].effects.writes
                    ):
                        step["receipt"] = write_receipt(item["arguments"], raw)
                    self.last_plan["steps_run"].append(step)
                if item["status"] != "success" and self.prefetching:
                    # A host read the planner did not ask for: nothing to hold.
                    self.prefetch_refused.add((item["tool"], json.dumps(item["arguments"])))
                elif item["status"] != "success":
                    # The tool refused the step. Sending it again unchanged would
                    # be refused again; the planner reads the error and decides.
                    self.held = {
                        "step_refused_by_tool": {
                            key: item[key] for key in ("event", "tool", "arguments", "status")
                        },
                        "error": raw if isinstance(raw, str) else item["status"],
                        "next": "This step did not happen. Read the error, then propose a "
                        "corrected plan or tell the customer.",
                    }
                    return self.held
            finally:
                self.save("agent_evidence", item)
        elif isinstance(message, UserMessage):
            state.conversation.append(dict(role="user", content=message.content))
            self.save("conversation", state.conversation[-1])
        else:
            raise ValueError("Unsupported native agent input")

    def prompt(self, state, view, feedback):
        # Evidence comes first: it changes least from one request to the next, so
        # the provider can reuse the longest prefix of the previous request.
        payload = dict(
            evidence=evidence_window(state.events),
            conversation=state.conversation,
            worklist={
                k: view[k]
                for k in ("coverage", "actions", "finish_allowed", "halted", "checks", "issue")
            },
            feedback=feedback,
            retrieved_evidence=state.retrieved,
        )
        if self.last_plan is not None:
            payload["worklist"]["last_plan"] = (
                self.last_plan
                if "outcome" in self.last_plan  # Settled before the host's own reads.
                else plan_progress(self.last_plan, view, self.held)
            )
        unread = unread_records(self.bridge.session.history, self.domain.references)
        if unread["records"]:
            payload["worklist"]["unread_records"] = unread
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
        ]

    def retrieve(self, selection, state):
        number = selection["event"]
        if type(number) is not int or not 1 <= number <= len(state.events):
            raise ValueError("Unknown evidence event")
        value = state.events[number - 1]
        walked = []
        for part in selection.get("path", []):
            value = self._step(value, part, walked)
            walked.append(part)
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

    @staticmethod
    def _step(value, part, walked):
        """One step of a retrieve path; a wrong step is told what the place holds."""
        where = "/".join(map(str, walked)) or "the event"
        if isinstance(value, dict):
            if part in value:
                return value[part]
            raise KeyError(
                f"{part!r} is not in {where}; it holds {sorted(value)[:40]}"
                + (" (a record's fields are under raw or normalized)" if not walked else "")
            )
        if isinstance(value, list):
            if type(part) is int and -len(value) <= part < len(value):
                return value[part]
            raise KeyError(f"{part!r} does not select an item of {where}, a list of {len(value)}")
        raise KeyError(f"{where} is a single value; the path cannot continue with {part!r}")

    def rank(self, selection, state):
        def result_for_event(number):
            if number > len(state.events) or state.events[number - 1]["status"] != "success":
                raise ValueError(f"Event {number} has no successful result")
            return state.events[number - 1]["raw"]

        return RankEvidence(**selection).evaluate(result_for_event)

    def blocked(self, error):
        """Feedback for a call the runtime monitor refused."""
        self.held = {
            "step_refused_by_monitor": {
                "tool": error.request["tool"],
                "arguments": error.request["arguments"],
            },
            "rules": error.checks,
            "next": "Nothing was sent to the tool. Propose a plan that meets these rules, "
            "for example one that reads the evidence again, or tell the customer.",
        }
        self.save("call_blocked", self.held)
        return self.held

    def dispatch(self, action_id):
        request = self.bridge.dispatch(action_id)
        return AssistantMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id=request.id,
                    name=request.tool.removeprefix(self.domain.name + "."),
                    arguments=thaw(request.arguments),
                )
            ],
        )

    def generate_next_message(self, message, state):
        feedback = self.receive(message, state)
        rejected = set()
        records_checked = False
        for _ in range(self.repair_limit + 1):
            view = self.bridge.view()
            # The one enabled step is taken without asking, unless it was just
            # refused: then the planner decides what comes next.
            if len(view["actions"]) == 1 and self.held is None:
                try:
                    return self.dispatch(view["actions"][0]["id"]), state
                except CallBlocked as error:
                    if self.prefetching:
                        self.prefetching = False  # The monitor refused a host read.
                    else:
                        feedback = self.blocked(error)
            if self.prefetch and self.started_prefetch(state, view):
                continue
            prompt = self.prompt(state, view, feedback)
            response = self.transport.complete(prompt, actor="agent", json_mode=True)
            try:
                choice = reply_json(response["choices"][0]["message"]["content"])
                if not isinstance(choice, dict):
                    raise ValueError(
                        "Return exactly one JSON object, one decision per reply. For several "
                        "changes, propose one plan_source segment that makes them all, or make "
                        "them one at a time"
                    )
                keys = set(choice)
                if keys == {"message"}:
                    if view["actions"] and self.held is None:
                        raise ValueError("Select a current action or replace the active plan")
                    if type(choice["message"]) is not str or not any(
                        character.isalnum() for character in choice["message"]
                    ):
                        # A lone "{" was sent to customers (retail run 20261125, task 18).
                        raise ValueError("Customer message must be text with words in it")
                    if self.review and not records_checked:
                        # Once per turn: is the planner asking for what is on record?
                        records_checked = True
                        held = self.on_record(prompt, response, choice["message"], state)
                        if held:
                            feedback = held
                            continue
                    text = self.checked(prompt, response, choice["message"])
                    state.conversation.append(dict(role="assistant", content=text))
                    self.save("conversation", state.conversation[-1])
                    return AssistantMessage(role="assistant", content=text), state
                if keys == {"plan_source"}:
                    feedback = self.installed(
                        self.bridge.propose(source=choice["plan_source"]), "your plan segment"
                    )
                elif keys == {"plan_id", "bindings"}:
                    feedback = self.installed(
                        self.bridge.propose(plan_id=choice["plan_id"], bindings=choice["bindings"]),
                        {"plan_id": choice["plan_id"], "bindings": choice["bindings"]},
                    )
                elif keys == {"action_id"}:
                    offered = [action["id"] for action in view["actions"]]
                    if choice["action_id"] not in offered:
                        raise ValueError(
                            f"No current action has ID {choice['action_id']!r}; "
                            + (
                                f"the current actions are {offered}"
                                if offered
                                else "no action is enabled now: propose a plan or write to "
                                "the customer"
                            )
                        )
                    try:
                        # The planner's own choice, so a refused step may be tried again.
                        reply = self.dispatch(choice["action_id"])
                        self.held = None
                        return reply, state
                    except CallBlocked as error:
                        feedback = self.blocked(error)
                elif keys in ({"retrieve"}, {"rank"}):
                    if "rank" in choice:
                        retrieved = {"selection": choice, "value": self.rank(choice["rank"], state)}
                    else:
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
                    break  # The same invalid decision again: no repair is coming this turn.
                rejected.add(signature)
        # A plan proved on the final repair attempt still gets its authorized
        # next step; accepting the repair must not silently discard its worklist.
        view = self.bridge.view()
        if len(view["actions"]) == 1 and self.held is None:
            return self.dispatch(view["actions"][0]["id"]), state
        # The repairs of this turn are used up. One last request may only answer
        # the customer, so the conversation goes on instead of ending in an error;
        # the plan and its evidence stay as they are for the next turn.
        feedback = {
            "repairs_exhausted": feedback,
            "next": "No more plans or retrievals this turn. Reply to the customer now with "
            '{"message": "..."}: say what is done, what is not done yet and why, and what '
            "you need from them, if anything.",
        }
        response = self.transport.complete(
            self.prompt(state, view, feedback), actor="agent", json_mode=True
        )
        try:
            choice = reply_json(response["choices"][0]["message"]["content"])
        except ValueError:
            choice = None
        if (
            not isinstance(choice, dict)
            or set(choice) != {"message"}
            or type(choice["message"]) is not str
            or not choice["message"].strip()
        ):
            raise RuntimeError("Plan repair/retrieval limit reached")
        self.save("repairs_exhausted", dict(message=choice["message"]))
        state.conversation.append(dict(role="assistant", content=choice["message"]))
        self.save("conversation", state.conversation[-1])
        return AssistantMessage(role="assistant", content=choice["message"]), state

    def started_prefetch(self, state, view):
        """Install a verified segment that reads the records results name, if any are unread.

        Only between plans: never while the planner's plan has steps left or
        stopped at a halt it must explain. The planner's last plan keeps the
        outcome it had, and these reads are not counted as its steps.
        """
        if view["actions"] or view["halted"] or self.held is not None:
            self.prefetching = False
            return False
        records = [
            item
            for item in unread_records(
                self.bridge.session.history, self.domain.references, largest=64
            )["records"]
            if (item["tool"], json.dumps(item["arguments"])) not in self.prefetch_refused
        ][:8]
        if not records:
            self.prefetching = False
            return False
        if self.last_plan is not None and "outcome" not in self.last_plan:
            self.last_plan = plan_progress(self.last_plan, view, self.held)
        lines = [
            f"    r{number} = tool({json.dumps(item['tool'])}, "
            + ", ".join(f"{name}={json.dumps(value)}" for name, value in item["arguments"].items())
            + ")"
            for number, item in enumerate(records)
        ]
        source = "def run() -> bool:\n" + "\n".join(lines) + "\n    return True\n"
        self.prefetching = True
        try:
            result = self.bridge.propose(source=source)
        except ValueError as error:
            result = {"proved": False, "error": str(error)}
        self.save("prefetch", dict(records=records, proved=result["proved"]))
        if not result["proved"]:
            self.prefetching = False
            self.prefetch_refused.update(
                (item["tool"], json.dumps(item["arguments"])) for item in records
            )
            return False
        return True

    def on_record(self, prompt, response, message, state):
        """Feedback naming recorded values that ``message`` asks the customer for, if any."""
        if not state.events or ("?" not in message and "please" not in message.lower()):
            return None  # Nothing is on record or nothing is asked: the check would find nothing.
        decision = response["choices"][0]["message"]["content"]
        reply = self.transport.complete(
            review_messages(prompt, decision, RECORDS_CHECK), actor="agent_review", json_mode=True
        )
        found = recorded_values(reply["choices"][0]["message"]["content"], state.events)
        self.save("records_check", dict(message=message, found=found))
        return records_feedback(found) if found else None

    def checked(self, prompt, response, message):
        """The message after the planner has checked it against the last write's receipt."""
        if not self.review or not reports_a_write(self.last_plan):
            return message
        decision = response["choices"][0]["message"]["content"]
        reply = self.transport.complete(
            review_messages(prompt, decision), actor="agent_review", json_mode=True
        )
        text = reviewed_message(message, reply["choices"][0]["message"]["content"])
        self.save("message_review", dict(original=message, sent=text, changed=text != message))
        return text

    def installed(self, feedback, proposed):
        """A newly proved plan replaces the one whose step was refused."""
        if feedback["proved"]:
            self.prefetching = False
            self.held = None
            self.last_plan = {"proposed": proposed, "steps_run": []}
        return feedback

    def stop(self, message=None, state=None):
        if (
            state is not None
            and self.bridge.pending
            and isinstance(message, (ToolMessage, MultiToolMessage))
        ):
            self.receive(message, state)
        self.bridge.checkpoint()
