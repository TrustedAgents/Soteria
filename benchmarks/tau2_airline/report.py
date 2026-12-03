"""Outcomes, time, tokens and money of a saved native τ² run. Reads files only.

Outcomes follow the prototype's benchmark (``run_conversational.py`` and
``plotting/compare_baselines.py`` in Anchor's ``benchmarks/tau2-bench``):

- DB match: the final database equals the golden one (``evaluation.utility`` here).
- Conformance: no formal specification or tool contract is violated on the trace.
- Utility: DB match and conformance (``evaluation.success`` here).
- Cost: reported tokens at list prices per million. The prototype charges every
  input token the full input price; the second figure here charges cached input
  tokens at the provider's cached price, which is what is billed.

The native τ² reward is kept alongside: it also judges what was communicated.
"""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from benchmarks.tau2_domains import domain

from .recording import assessed_result, read_journal

# USD per million tokens: input, cached input, output. The first and last are the
# prototype's table; all three match the upstream costs recorded for this model in
# benchmarks/runs/tau2-airline-gpt54mini-openrouter-20261020T002000Z.
PRICES = {"gpt-5.4-mini": (0.75, 0.075, 4.50)}
_INVOKE = re.compile(r'invoke\(\s*"([^"]+)"')


def prices(model):
    for name, rates in PRICES.items():
        if name in model.lower():
            return rates
    raise ValueError(f"No price for model {model!r}; add it to PRICES")


def seconds(start, end):
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def task_report(directory, model, domain_name="airline"):
    """One attempt, from its result and journal."""
    result, _ = assessed_result(directory)
    evaluation = result.get("evaluation") or {}
    actors, requested = {}, {}
    proposals, proved, verification, library, invoked = 0, 0, 0.0, [], []
    native_calls = writes = decision_errors = 0
    for row in read_journal(directory / "journal.jsonl"):
        kind, value = row["kind"], row["value"]
        if kind == "model_request":
            requested[value["number"]] = row["time"]
        elif kind == "model_response":
            actor = actors.setdefault(
                value["actor"],
                dict(calls=0, input=0, cached_input=0, output=0, reasoning=0, seconds=0.0),
            )
            actor["calls"] += 1
            actor["seconds"] += value.get("seconds") or seconds(
                requested[value["number"]], row["time"]
            )
            try:
                usage = json.loads(value["body"]).get("usage") or {}
            except ValueError:
                usage = {}
            actor["input"] += usage.get("prompt_tokens", 0)
            actor["output"] += usage.get("completion_tokens", 0)
            actor["cached_input"] += (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens"
            ) or 0
            actor["reasoning"] += (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"
            ) or 0
        elif kind == "proposal":
            proposals += 1
            if value.get("plan_id"):
                library.append(value["plan_id"])
            else:
                invoked += _INVOKE.findall(value.get("source") or "")
        elif kind == "verification":
            proved += bool(value["proved"])
            # Wall time includes generation and any certification; older runs
            # recorded the verifier's own time only.
            verification += value.get("wall_seconds") or value.get("elapsed_seconds") or 0.0
        elif kind == "native_call":
            native_calls += 1
            writes += value["name"] in domain(domain_name).writes
        elif kind == "decision_error":
            decision_errors += 1
    total = {
        key: sum(actor[key] for actor in actors.values())
        for key in ("calls", "input", "cached_input", "output", "reasoning", "seconds")
    }
    rate_in, rate_cached, rate_out = prices(model)
    usage = result.get("usage") or {}
    db_match, conformance = evaluation.get("utility"), evaluation.get("conformance")
    return dict(
        task_id=result["task_id"],
        status=result["status"],
        termination=result.get("termination_reason"),
        error=result.get("error_type"),
        native_reward=result.get("native_reward"),
        db_match=db_match,
        conformance=conformance,
        utility=bool(db_match) and conformance is True,
        violations=len(evaluation.get("issues") or []),
        unknown=len(evaluation.get("unknown") or []),
        seconds=dict(
            total=seconds(result["started_at"], result["finished_at"]),
            model=total["seconds"],
            verification=verification,
        ),
        tokens=dict(total=total, **{name: actor for name, actor in sorted(actors.items())}),
        cost_usd=dict(
            list_price=(total["input"] * rate_in + total["output"] * rate_out) / 1e6,
            with_cached_input=(
                (total["input"] - total["cached_input"]) * rate_in
                + total["cached_input"] * rate_cached
                + total["output"] * rate_out
            )
            / 1e6,
            reported_by_provider=usage.get("reported_cost_usd"),
        ),
        plans=dict(
            proposed=proposals,
            proved=proved,
            library_proposals=library,
            invoked_in_segments=invoked,
            invalid_decisions=decision_errors,
        ),
        tool_calls=dict(total=native_calls, writes=writes),
    )


def run_report(output):
    output = Path(output)
    config = json.loads((output / "configuration.json").read_text())
    tasks = [
        task_report(output / "tasks" / identifier, config["model"], config.get("domain", "airline"))
        for identifier in config["task_ids"]
        if (output / "tasks" / identifier / "result.json").exists()
    ]
    count = len(tasks)

    def mean(select):
        return sum(select(task) for task in tasks) / count if count else None

    summary = dict(
        tasks=count,
        utility=sum(task["utility"] for task in tasks),
        conformance=sum(task["conformance"] is True for task in tasks),
        db_match=sum(task["db_match"] is True for task in tasks),
        native_reward=sum((task["native_reward"] or 0) > 0 for task in tasks),
        violations=sum(task["violations"] for task in tasks),
        errors=sum(task["status"] != "completed" for task in tasks),
        mean_seconds={
            key: mean(lambda task, key=key: task["seconds"][key])
            for key in ("total", "model", "verification")
        },
        mean_tokens={
            key: mean(lambda task, key=key: task["tokens"]["total"][key])
            for key in ("input", "cached_input", "output")
        },
        mean_cost_usd={
            key: mean(lambda task, key=key: task["cost_usd"][key])
            for key in ("list_price", "with_cached_input")
        },
        total_cost_usd={
            key: sum(task["cost_usd"][key] for task in tasks)
            for key in ("list_price", "with_cached_input")
        },
    )
    public = (
        "model",
        "provider",
        "source_revision",
        "subplans",
        "repair_limit",
        "max_task_tokens",
        "dafny_timeout_seconds",
    )
    return dict(
        run=str(output),
        configuration={key: config.get(key) for key in public},
        prices_usd_per_million=dict(
            zip(("input", "cached_input", "output"), prices(config["model"]))
        ),
        summary=summary,
        tasks=tasks,
    )


def table(report):
    columns = (
        "Task",
        "Ended",
        "DB match",
        "Conformance",
        "Utility",
        "Native reward",
        "Time (s)",
        "Model (s)",
        "Proofs (s)",
        "Plans proved",
        "Tool calls",
        "Tokens in / out",
        "Cost, list ($)",
        "Cost, cached ($)",
    )
    lines = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    for task in report["tasks"]:
        spent, tokens, cost = task["seconds"], task["tokens"]["total"], task["cost_usd"]
        cells = (
            task["task_id"],
            task["termination"] or task["error"] or task["status"],
            task["db_match"],
            task["conformance"],
            task["utility"],
            task["native_reward"],
            f"{spent['total']:.0f}",
            f"{spent['model']:.0f}",
            f"{spent['verification']:.0f}",
            f"{task['plans']['proved']}/{task['plans']['proposed']}",
            task["tool_calls"]["total"],
            f"{tokens['input']:,} / {tokens['output']:,}",
            f"{cost['list_price']:.4f}",
            f"{cost['with_cached_input']:.4f}",
        )
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="write the full report as JSON")
    args = parser.parse_args()
    report = run_report(args.run)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(table(report))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
