"""Deterministic sizes and local timings: how plan generation, evidence and policy checks scale.

Run: python -m benchmarks.review_scaling --output benchmarks/results/review-scaling.json
No model, external tool, or verifier process is invoked. Timings are local
observations; tests enforce structural growth instead of elapsed-time thresholds.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

from soteria import Effects, Policy, Specification, TaskType, ToolDefinition, load_configuration
from soteria.authoring import (
    Field,
    Operation,
    Operator,
    PlanDefinition,
    Primitive,
    RecordType,
    State,
    Terminal,
    Transition,
    Variable,
    literal,
)
from soteria.interfaces.policies import CheckPhase
from soteria.language.plans import ChoiceMode
from soteria.language.values import dumps, freeze
from soteria.runtime.checks import PolicyChecker, check_policies
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.evidence import resolve_evidence
from soteria.runtime.provenance import EvidenceExpression, compose_evidence, evidence_data
from soteria.verification.dafny.plans import generate_plan

READ = ToolDefinition("review.read", RecordType(), Primitive.INT, effects=Effects((), ()))
TASK = TaskType("review.task")


def configuration(with_policy=False):
    policies = ()
    if with_policy:
        formula = Operation(
            Operator.GE,
            (
                Operation(Operator.LENGTH, (Field(Variable("results"), READ.id),)),
                literal(0),
            ),
        )
        policies = (
            SimpleNamespace(
                namespace="review.policies",
                version="1",
                types=(),
                policies=(
                    Policy(
                        "review.policy",
                        "Result counts remain nonnegative",
                        (Specification("review.count", formula),),
                    ),
                ),
            ),
        )
    return load_configuration(
        tools=(SimpleNamespace(namespace="review.tools", version="1", types=(), tools=(READ,)),),
        policies=policies,
        task_types=(TASK,),
    )


def measured(function, samples=3):
    times = []
    for _ in range(samples):
        started = perf_counter()
        result = function()
        times.append(perf_counter() - started)
    return result, median(times)


def graph_sizes():
    snapshot = configuration()
    rows = []
    for size in (12, 13, 64, 128):
        plan = PlanDefinition(
            "review.diamond",
            "s0",
            tuple(
                State(
                    f"s{i}",
                    (Transition(f"a{i}", f"s{i + 1}"), Transition(f"b{i}", f"s{i + 1}")),
                    ChoiceMode.NONDETERMINISTIC,
                )
                for i in range(size - 1)
            )
            + (State(f"s{size - 1}", terminal=Terminal.ACCEPT),),
        )
        program, elapsed = measured(lambda: generate_plan(snapshot, plan, TASK.id, {}))
        rows.append(
            {
                "states": size,
                "source_bytes": len(program.source.encode()),
                "generation_seconds_median": elapsed,
            }
        )
    return rows


def evidence_sizes():
    event = CallEvent(1, CallRequest("read", READ.id, {}), ToolOutcome(OutcomeStatus.SUCCESS, 7))
    rows = []
    for count in (6, 12, 24, 48):

        def build():
            recipe = EvidenceExpression.from_result("read")
            for _ in range(count):
                recipe = compose_evidence(
                    Operation(Operator.ADD, (Variable("x"), Variable("x"))), {"x": recipe}
                )
            return recipe

        recipe, composition = measured(build)
        encoded, serialization = measured(lambda: dumps(evidence_data(recipe)))
        result, evaluation = measured(lambda: resolve_evidence(recipe, {READ.id: READ}, (event,)))
        assert result.value == 7 * 2**count
        rows.append(
            {
                "doublings": count,
                "shared_computations": len(recipe.computations),
                "sources": len(recipe.sources),
                "serialized_bytes": len(encoded.encode()),
                "composition_seconds_median": composition,
                "serialization_seconds_median": serialization,
                "evaluation_seconds_median": evaluation,
            }
        )
    return rows


def policy_costs():
    snapshot, constrained = configuration(), configuration(True)
    events = tuple(
        CallEvent(i, CallRequest(f"read{i}", READ.id, {}), ToolOutcome(OutcomeStatus.SUCCESS, i))
        for i in range(1, 5001)
    )
    rows = []
    for size in (0, 1000, 5000):

        class CountedHistory:
            iterations = 0

            def __iter__(self):
                self.iterations += 1
                yield from events[:size]

        history = CountedHistory()
        checks, elapsed = measured(
            lambda: check_policies(snapshot, TASK.id, freeze({}), history, CheckPhase.FINISH)
        )
        assert checks == ()
        rows.append(
            {
                "events": size,
                "empty_policy_check_seconds_median": elapsed,
                "history_iterations": history.iterations,
            }
        )
    cumulative = []
    for size in (100, 500):

        def full():
            for index in range(1, size + 1):
                result = check_policies(
                    constrained, TASK.id, freeze({}), events[:index], CheckPhase.AFTER_CALL
                )
                assert not any(item.blocks for item in result)

        def incremental():
            checker = PolicyChecker(constrained, TASK.id, {})
            for event in events[:size]:
                checker.append(event)
                assert not any(item.blocks for item in checker.check_current(CheckPhase.AFTER_CALL))

        _, complete = measured(full)
        _, indexed = measured(incremental)
        cumulative.append(
            {
                "events": size,
                "full_prefix_checks_seconds_median": complete,
                "incremental_checks_seconds_median": indexed,
                "full_history_rows_validated": size * (size + 1) // 2,
                "incremental_rows_validated": size,
            }
        )
    return {"empty_policy": rows, "cumulative": cumulative}


def run():
    return {
        "scope": "Local generation and runtime microbenchmarks; no model calls or solver timing",
        "samples_per_timing": 3,
        "shared_verification_graph": graph_sizes(),
        "shared_provenance": evidence_sizes(),
        "policy_checks": policy_costs(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
