"""Matched prompt layouts with bounded retention of explicitly retrieved pages."""

from collections import OrderedDict

from soteria.guidance.rendering import estimate_tokens
from soteria.language.plan_encoding import plan_data
from soteria.language.values import dumps, freeze
from soteria.runtime.events import event_data


class PromptRenderer:
    def __init__(self, session, layout, *, evidence_tokens=4096):
        if layout not in ("compact", "full_context"):
            raise ValueError("Unknown comparison layout")
        if type(evidence_tokens) is not int or evidence_tokens < 1:
            raise ValueError("Retained evidence budget must be positive")
        self.session, self.layout, self.evidence_tokens = session, layout, evidence_tokens
        self.pages = OrderedDict()
        self.bindings = {}
        self.plan = None

    def phase(self, plan, bindings):
        self.plan, self.bindings = plan, freeze(bindings)
        self.pages.clear()

    def __call__(self, observation):
        feedback = None if observation.feedback is None else observation.feedback.data
        current, evicted = None, []
        if feedback is not None:
            current = (feedback["ref"], feedback.get("path", ()), feedback.get("offset"))
            if "value" in feedback:
                self.pages.pop(current, None)
                self.pages[current] = feedback
        while (
            self.pages
            and estimate_tokens(dumps(freeze(tuple(self.pages.values())))) > self.evidence_tokens
        ):
            key, _ = self.pages.popitem(last=False)
            evicted.append({"ref": key[0], "path": key[1], "offset": key[2]})
        payload = {
            "task": self.session.context,
            "phase_plan": None if self.plan is None else self.plan.id,
            "view": observation.view,
            "feedback": feedback,
            "retained_evidence": tuple(page for key, page in self.pages.items() if key != current),
            "evicted_evidence": tuple(evicted),
        }
        if self.layout == "full_context":
            full = self.session.retrieve("snapshot", 1000000, cursor=observation.guidance.cursor)
            if full.data.get("needs_expansion"):
                raise ValueError("Full-context snapshot exceeds the comparison renderer limit")
            payload.update(
                {
                    "view": full.data["value"],
                    "plan": None if self.session.plan is None else plan_data(self.session.plan),
                    "phase_bindings": self.bindings,
                    "history": tuple(event_data(event) for event in self.session.history),
                    "decisions": self.session.decision_bindings,
                }
            )
        return dumps(freeze(payload))
