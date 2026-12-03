"""Scripted plans in the saved contexts of the sample run. No model is called.

Each probe restores a task's session (checkpoint) and airline database (final
state), proposes a plan as a planner might, and records the verifier's verdict
and feedback. A plan can then be run step by step: every call goes through the
runtime monitor and, if allowed, the native airline tool. ``unverified=True``
installs a rejected plan without a proof, to see what the monitor does alone.
"""
import json
import sys
import time
from pathlib import Path

from tau2.data_model.message import ToolCall

from benchmarks.tau2_airline.bridge import Bridge, shared_engine
from benchmarks.tau2_airline.catalog import TOOL_MAP, WRITES
from benchmarks.tau2_airline.native import environment
from benchmarks.tau2_airline.normalization import decode_response
from benchmarks.tau2_airline.plans import AirlinePlans
from benchmarks.tau2_airline.policies import TASK
from soteria.authoring import parse_plan
from soteria.language.values import freeze, thaw
from soteria.runtime.checkpoints import SessionCheckpoint

RUN = Path("/home/mikedh/Soteria/benchmarks/runs/tau2-airline-gpt54mini-portkey-sample-20261119a")
DATA = RUN / "inputs/tau2/domains/airline"


class Probe:
    def __init__(self, task):
        self.task, self.directory = task, RUN / "tasks" / task
        self.rows, self.records = [], []
        engine = shared_engine(60)
        self.bridge = Bridge(engine, lambda kind, value: self.rows.append((kind, value)))
        checkpoint = json.loads((self.directory / "checkpoint.json").read_text())
        self.bridge.session = engine.restore_session(
            SessionCheckpoint(freeze(checkpoint)), task_type=TASK.id
        )
        self.env = environment(DATA)
        database = json.loads((self.directory / "final_database.json").read_text())
        self.env.tools.db = type(self.env.tools.db).model_validate(database)
        self.golden = json.loads((self.directory / "golden_database.json").read_text())
        self.history_at_start = len(self.bridge.session.history)

    def matches_golden(self):
        return self.env.tools.db.model_dump(mode="json") == self.golden

    def propose(self, label, *, unverified=False, **proposal):
        record = dict(task=self.task, label=label, proposal=proposal, steps=[])
        self.records.append(record)
        started = time.time()
        try:
            feedback = self.bridge.propose(**proposal)
        except Exception as exc:  # A plan that does not parse, or a refused proposal.
            record.update(verdict="not accepted", error=f"{type(exc).__name__}: {exc}")
            return record
        record.update(
            verdict="proved" if feedback["proved"] else "rejected",
            seconds=round(time.time() - started, 1),
            feedback=feedback,
            installed="verified" if feedback["proved"] else None,
        )
        if not feedback["proved"] and unverified:
            if "source" in proposal:
                plan = parse_plan(
                    proposal["source"],
                    plan_id=f"airline.segment{self.bridge.plans}",
                    tools=TOOL_MAP,
                    plans={p.id: p for p in AirlinePlans.plans},
                ).plan
                bindings = {}
            else:
                plan = next(p for p in AirlinePlans.plans if p.id == proposal["plan_id"])
                bindings = proposal.get("bindings") or {}
            self.bridge.session.install_unverified_plan(plan, bindings)
            record["installed"] = "unverified"
        return record

    def run(self, record, limit=12):
        """Execute enabled steps one at a time until the plan ends, halts or is blocked."""
        if not record.get("installed"):
            return record
        for _ in range(limit):
            view = self.bridge.view()
            if not view["actions"]:
                record["end"] = dict(
                    halted=view.get("halted"),
                    finish_allowed=view.get("finish_allowed"),
                    coverage=view.get("coverage"),
                    issue=view.get("issue"),
                )
                break
            action = view["actions"][0]
            step = dict(enabled=len(view["actions"]))
            record["steps"].append(step)
            try:
                request = self.bridge.dispatch(action["id"])
            except ValueError as exc:
                blocked = [value for kind, value in self.rows if kind == "authorization"][-1]
                step.update(
                    tool=blocked["request"]["tool"].removeprefix("airline."),
                    arguments=blocked["request"]["arguments"],
                    monitor="BLOCKED",
                    checks=blocked["checks"],
                    message=str(exc)[:400],
                )
                record["end"] = dict(blocked=True)
                break
            name = request.tool.removeprefix("airline.")
            step.update(tool=name, arguments=thaw(request.arguments), monitor="allowed")
            reply = self.env.get_response(
                ToolCall(id=request.id, name=name, arguments=thaw(request.arguments), requestor="assistant")
            )
            raw = decode_response(name, reply.content, error=reply.error)
            try:
                event = self.bridge.observe(request.id, raw, error=reply.error)
                step.update(status=event.outcome.status.value, write=name in WRITES)
                if reply.error:
                    step["tool_error"] = str(raw)[:300]
            except ValueError as exc:
                step.update(status="stopped", message=str(exc)[:400], tool_error=str(raw)[:300])
                record["end"] = dict(stopped=True)
                break
        else:
            record["end"] = dict(limit=True)
        record["db_matches_golden"] = self.matches_golden()
        return record


def show(record):
    proposal = record["proposal"]
    what = proposal.get("plan_id") and f"{proposal['plan_id']} {json.dumps(proposal.get('bindings'))}" or "segment"
    print(f"\n[task {record['task']}] {record['label']}")
    print(f"  proposal: {what}")
    if "source" in proposal:
        for number, text in enumerate(proposal["source"].rstrip().splitlines(), 1):
            print(f"    {number:2d} | {text}")
    if record["verdict"] == "not accepted":
        print(f"  NOT ACCEPTED: {record['error'][:400]}")
        return
    print(f"  verifier: {record['verdict'].upper()} in {record['seconds']} s")
    feedback = record["feedback"]
    for failure in feedback["failures"]:
        subject = failure.get("subject", "?").removeprefix("tau2.").removesuffix(".spec")
        print(f"    - {failure.get('kind')} {subject} at line {failure.get('source_line')} ({failure.get('phase')}): {failure.get('rule') or failure.get('message')}")
    if feedback["unsupported"]:
        print("    unsupported:", feedback["unsupported"])
    if feedback["diagnostics"]:
        print("    raw diagnostics sent:", " ".join(feedback["diagnostics"].split())[:400])
    if record.get("installed"):
        print(f"  installed: {record['installed']}")
    for step in record["steps"]:
        line = f"    {step.get('tool')}({json.dumps(step.get('arguments'))[:150]}): monitor {step.get('monitor')}"
        if step.get("monitor") == "BLOCKED":
            line += " " + json.dumps(step.get("checks"))[:500]
        else:
            line += f" -> {step.get('status')}" + (f" [{step['tool_error']}]" if step.get("tool_error") else "")
        print(line)
    if "end" in record:
        print(f"  ended: {record['end']} | database matches the golden one: {record.get('db_matches_golden')}")


if __name__ == "__main__":
    print("usage: import and script", file=sys.stderr)
