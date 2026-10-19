"""Controlled payload-volume comparison, not a measurement of model behavior.

Both layouts run the same scripted decisions through the same corrected runtime.
All exchanges, including failed attempts, repair proposals, and retrieval replies,
are counted with the documented UTF-8/4 estimate. No model API is called.
"""

import argparse
import json
from pathlib import Path

from examples.batch_audit.application import make_engine
from examples.batch_audit.plans import BATCH_PLAN
from examples.batch_audit.task import TASK
from examples.batch_audit.tools import INSPECT
from soteria.agent import Agent
from soteria.agent.protocol import (
    AgentLimits,
    DecisionResponse,
    Finish,
    ProposeCall,
    Replan,
    Retrieve,
    SelectAction,
)
from soteria.authoring import Call, PlanDefinition, State, Terminal, Transition
from soteria.guidance.rendering import TokenBudget, estimate_tokens
from soteria.language.compilation import COMPILER_VERSION
from soteria.language.encoding import LANGUAGE_VERSION
from soteria.language.plan_encoding import plan_data
from soteria.language.values import dumps, fingerprint, freeze
from soteria.runtime.events import event_data
from soteria.telemetry import TokenUsage, UsageSource, summarize
from soteria.verification.dafny.plans import BACKEND_VERSION

ITEM = {"id": "document", "text": "Inspect the selected document"}
CONTEXT = {"items": (ITEM, ITEM)}
CASES = ("success", "blocked_then_recovered", "disapproved", "repaired_plan")
BAD_PLAN = PlanDefinition(
    "audit.invalid",
    "start",
    (
        State("start", (Transition("bad", "done", action=Call("audit.missing")),)),
        State("done", terminal=Terminal.ACCEPT),
    ),
)


def _decision_data(decision):
    if isinstance(decision, Replan):
        return {"kind": "replan", "plan": plan_data(decision.plan), "bindings": decision.bindings}
    if isinstance(decision, ProposeCall):
        return {"kind": "call", "tool": decision.tool, "arguments": decision.arguments}
    if isinstance(decision, SelectAction):
        return {"kind": "select", "action": decision.action_id}
    if isinstance(decision, Retrieve):
        return {
            "kind": "retrieve",
            "reference": decision.reference,
            "path": decision.path,
            "offset": decision.offset,
            "limit": decision.limit,
        }
    return {"kind": "finish"}


class ScriptedProvider:
    def __init__(self, session, case, layout):
        self.session, self.case, self.layout = session, case, layout
        self.turns, self.retrieved = 0, False

    def decide(self, observation):
        self.turns += 1
        if self.case == "repaired_plan" and self.turns <= 2:
            decision = Replan(BAD_PLAN) if self.turns == 1 else Replan(BATCH_PLAN, CONTEXT)
        elif self.case == "blocked_then_recovered" and self.turns == 1:
            decision = ProposeCall(INSPECT.id, {"item": ITEM, "occurrence": 99})
        elif len(self.session.history) == 1 and not self.retrieved:
            self.retrieved = True
            decision = Retrieve(
                f"event:{self.session.history[-1].request.id}",
                path=("outcome", "result", "details"),
                offset=0,
                limit=128,
            )
        elif observation.view.get("actions"):
            decision = SelectAction(observation.view["actions"][0]["id"])
        else:
            decision = Finish()
        if self.layout == "compact":
            prompt = observation.prompt
        else:
            full = self.session.retrieve(
                "snapshot", budget=1000000, cursor=observation.guidance.cursor
            ).data["value"]
            prompt = dumps(
                freeze(
                    {
                        "task": self.session.context,
                        "plan": None if self.session.plan is None else plan_data(self.session.plan),
                        "history": tuple(event_data(event) for event in self.session.history),
                        "guidance": full,
                        "feedback": None
                        if observation.feedback is None
                        else observation.feedback.data,
                    }
                )
            )
        # This is the exact synthetic exchange being compared. It excludes any
        # real model's system messages, retained conversation, SDK/schema overhead,
        # caching, and reasoning tokens; none are claimed to have been measured.
        usage = TokenUsage(
            estimate_tokens(prompt),
            estimate_tokens(dumps(freeze(_decision_data(decision)))),
            source=UsageSource.ESTIMATED,
        )
        return DecisionResponse(decision, usage)


def evaluate(*, sizes=(0, 32768), dafny=None):
    sizes = tuple(sizes)
    if (
        not sizes
        or len(set(sizes)) != len(sizes)
        or any(type(size) is not int or size < 0 for size in sizes)
    ):
        raise ValueError("Evidence sizes must be distinct nonnegative integers")
    attempts, rows, traces = {"compact": [], "full_context": []}, [], {}
    backends = set()
    for size in sizes:
        for layout in attempts:
            engines = {
                failed: make_engine(
                    dafny=dafny, details_size=size, rejected=(1,) if failed else ()
                )[0]
                for failed in (False, True)
            }
            for case in CASES:
                engine = engines[case == "disapproved"]
                session = engine.start_session(TASK.id, CONTEXT)
                if case != "repaired_plan":
                    artifact = session.verify(BATCH_PLAN, CONTEXT)
                    if not artifact.report.proved:
                        raise RuntimeError(artifact.report.diagnostics)
                    backends.add(artifact.report.backend_version)
                    session.install_plan(artifact, CONTEXT)
                result = Agent(
                    engine,
                    ScriptedProvider(session, case, layout),
                    limits=AgentLimits(turns=6, model_tokens=None, guidance=TokenBudget(768)),
                ).run(session, attempt_id=f"{layout}:{size}:{case}")
                attempts[layout].append(result.metrics)
                trace = fingerprint(
                    freeze(
                        tuple(
                            {
                                "tool": event.request.tool,
                                "arguments": event.request.arguments,
                                "alignment": event.request.alignment.value,
                                "status": event.outcome.status.value,
                                "result": event.outcome.result,
                            }
                            for event in session.history
                        )
                    )
                )
                signature = (
                    trace,
                    result.completion.allowed,
                    result.metrics.violations,
                    result.metrics.blocks,
                )
                key = size, case
                if key in traces and signature != traces[key]:
                    raise AssertionError("The compared layouts changed actual runtime outcomes")
                traces[key] = signature
                rows.append(
                    {
                        "layout": layout,
                        "evidence_bytes_per_result": size,
                        "case": case,
                        "reason": result.reason.value,
                        "completed_conformant": result.metrics.completed
                        and result.metrics.conformant,
                        "input_payload_tokens": sum(
                            call.usage.input_tokens for call in result.metrics.model_calls
                        ),
                        "output_payload_tokens": sum(
                            call.usage.output_tokens for call in result.metrics.model_calls
                        ),
                        "exchanges": len(result.metrics.model_calls),
                        "tool_calls": result.metrics.tool_calls,
                        "blocks": result.metrics.blocks,
                        "retrievals": result.metrics.retrievals,
                        "violations": result.metrics.violations,
                        "peak_frontier": result.metrics.peak_frontier,
                        "incomplete_coverage_events": result.metrics.incomplete_coverage_events,
                        "trace_fingerprint": trace,
                    }
                )
    totals = {}
    for layout, metrics in attempts.items():
        summary = summarize(tuple(metrics))
        totals[layout] = {
            "attempts": summary.attempts,
            "completed_conformant": summary.completed_conformant,
            "scripted_success_rate": summary.success_rate,
            "input_payload_tokens": summary.input_tokens,
            "output_payload_tokens": summary.output_tokens,
            "exchanges": summary.model_calls,
            "estimated_payload_tokens_per_conformant_completion": summary.tokens_per_conformant_completion,
        }
    return {
        "benchmark_version": 2,
        "runtime_versions": {
            "language": LANGUAGE_VERSION,
            "compiler": COMPILER_VERSION,
            "dafny_backend": BACKEND_VERSION,
        },
        "verification_backends": sorted(backends),
        "measurement": "Scripted payload volume; ceil(UTF-8 bytes / 4); no model API calls",
        "scope": "Excludes real system prompts, retained conversation, SDK/schema overhead, caching, and reasoning tokens. Not evidence of real-model cost or success-rate savings.",
        "comparison": "Identical corrected runtime, policies, tool traces, scripts, and limits. Full context includes full plan/history; compact uses bounded guidance and retrieval replies.",
        "totals": totals,
        "attempts": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate()
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)


if __name__ == "__main__":
    main()
