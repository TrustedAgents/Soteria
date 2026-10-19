"""Profile measured runtime work separately from model-token estimates."""

import argparse
import cProfile
import gc
import json
import platform
import statistics
import tracemalloc
from pathlib import Path
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace

from soteria import Effects, Primitive, RecordType, Soteria, TaskType, ToolContract, ToolDefinition
from soteria.adapters.execution import CallableExecutor
from soteria.authoring import (
    Binding,
    Call,
    ChoiceMode,
    PlanDefinition,
    State,
    Terminal,
    Transition,
    literal,
    parse_expression,
)
from soteria.guidance.rendering import apply_guidance
from soteria.language.compilation import COMPILER_VERSION
from soteria.language.encoding import LANGUAGE_VERSION
from soteria.verification.dafny.plans import BACKEND_VERSION

ARGS = RecordType((("group", Primitive.INT),))
RESULT = RecordType((("group", Primitive.INT), ("payload", Primitive.STRING)))
READ = ToolDefinition(
    "profile.read",
    ARGS,
    RESULT,
    ToolContract(
        ensures=parse_expression("result.group == args.group", {"args": ARGS, "result": RESULT})
    ),
    Effects((), ()),
)
TASK = TaskType("profile.task")


def fanout_plan(frontiers, groups):
    if (
        type(frontiers) is not int
        or type(groups) is not int
        or not 1 <= groups <= frontiers
        or frontiers % groups
    ):
        raise ValueError("Groups must evenly partition a positive frontier count")
    return PlanDefinition(
        "profile.fanout",
        "start",
        (
            State(
                "start",
                tuple(
                    Transition(f"route_{index}", f"branch_{index}") for index in range(frontiers)
                ),
                ChoiceMode.NONDETERMINISTIC,
            ),
            *(
                State(
                    f"branch_{index}",
                    (
                        Transition(
                            f"read_{index}",
                            "done",
                            action=Call(
                                READ.id, (Binding("group", literal(index % groups)),), "result"
                            ),
                        ),
                    ),
                )
                for index in range(frontiers)
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("result", RESULT),)),
    )


def _profile_seconds(profile, names):
    return sum(
        entry.totaltime
        for entry in profile.getstats()
        if not isinstance(entry.code, str)
        and entry.code.co_filename.endswith("soteria/guidance/tracker.py")
        and entry.code.co_name in names
    )


def measure(frontiers, groups, payload_bytes, repeats, *, dafny=None):
    plan = fanout_plan(frontiers, groups)
    engine = Soteria(
        tools=(SimpleNamespace(namespace="profile.tools", version="1", types=(), tools=(READ,)),),
        task_types=(TASK,),
        dafny=dafny,
        executor=CallableExecutor(
            (READ,), {READ.id: lambda group: {"group": group, "payload": "x" * payload_bytes}}
        ),
        frontier_limit=max(1024, frontiers + 1),
    )
    proving = engine.start_session(TASK.id)
    started = perf_counter_ns()
    artifact = proving.verify(plan, {})
    verification_ns = perf_counter_ns() - started
    if not artifact.report.proved:
        raise RuntimeError(artifact.report.diagnostics)
    samples = []
    for repetition in range(repeats):
        run = engine.start_session(TASK.id)
        run.install_plan(artifact, {})
        assert len(run.frontier.configurations) == frontiers
        started = perf_counter_ns()
        guidance = run.guidance(512)
        rendering_ns = perf_counter_ns() - started
        view = apply_guidance(None, guidance)
        actions = run.retrieve("actions", 100000, cursor=guidance.cursor).data["value"]
        assert len(actions) == groups
        selected = actions[0]
        candidates = selected["alternatives"]
        assert candidates == frontiers // groups
        request = run.action_request(selected["id"], f"observed-{repetition}", guidance.cursor)
        if tracemalloc.is_tracing():
            raise RuntimeError("Run profiling in a process without another tracemalloc owner")
        gc.collect()
        profile = cProfile.Profile(timer=perf_counter)
        tracemalloc.start()
        try:
            profile.enable()
            started = perf_counter_ns()
            execution = engine.execute(run, request)
            lifecycle_ns = perf_counter_ns() - started
            profile.disable()
            retained, peak = tracemalloc.get_traced_memory()
        finally:
            profile.disable()
            tracemalloc.stop()
        assert execution.dispatched and run.before_finish().allowed
        assert len(run.history) == 1 and len(run.frontier.configurations) == 1
        assert run.history[0].outcome.result["payload"] == "x" * payload_bytes
        samples.append(
            {
                "tracking_ns": round(_profile_seconds(profile, {"prepare", "commit"}) * 1e9),
                "lifecycle_ns": lifecycle_ns,
                "rendering_ns": rendering_ns,
                "retained_python_bytes": retained,
                "peak_python_bytes": peak,
                "guidance_estimated_tokens": guidance.tokens,
                "rendered_actions": len(view.get("actions", ())),
                "distinct_actions": len(actions),
                "needs_expansion": view["needs_expansion"],
                "selected_alternatives": candidates,
                "incompatible_pruned": frontiers - candidates,
                # Every selected successor has the same location, values, and provenance.
                "equivalent_configurations_merged": candidates - len(run.frontier.configurations),
                "completed_conformant": True,
                "actual_tool_calls": len(run.history),
                "coverage": run.frontier.coverage.value,
            }
        )
    return {
        "frontiers": frontiers,
        "groups": groups,
        "payload_bytes": payload_bytes,
        "verification_request_ns": verification_ns,
        "verification_backend": artifact.report.backend_version,
        "samples": samples,
        "medians": {
            key: statistics.median(sample[key] for sample in samples)
            for key in (
                "tracking_ns",
                "lifecycle_ns",
                "rendering_ns",
                "peak_python_bytes",
                "guidance_estimated_tokens",
            )
        },
    }


def evaluate(
    *,
    cases=((1, 1), (8, 1), (64, 1), (256, 1), (64, 8), (256, 8)),
    sizes=(0, 32768),
    repeats=5,
    dafny=None,
):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Repeats must be a positive integer")
    sizes = tuple(sizes)
    if not sizes or any(type(size) is not int or size < 0 for size in sizes):
        raise ValueError("Payload sizes must be nonnegative integers")
    return {
        "benchmark_version": 1,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "runtime_versions": {
            "language": LANGUAGE_VERSION,
            "compiler": COMPILER_VERSION,
            "dafny_backend": BACKEND_VERSION,
        },
        "measurement": "Instrumented wall time with cProfile and traced Python allocations; no model calls",
        "scope": "Tracking time sums nonoverlapping prepare/commit cumulative times. Memory covers the entire mediated call, including profiling overhead and payload allocation, excluding preexisting plan/session state, native allocations and Dafny. Merge/prune counts apply to this one-step convergent fixture only.",
        "cases": [
            measure(frontiers, groups, size, repeats, dafny=dafny)
            for frontiers, groups in cases
            for size in sizes
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(evaluate(), indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(report, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)


if __name__ == "__main__":
    main()
