"""Run matched real-model attempts on three explicitly adapted airline tasks."""

import argparse
import json
import os
import platform
import tempfile
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

from benchmarks.model_provider import ResponsesProvider
from soteria.language.compilation import COMPILER_VERSION
from soteria.language.encoding import LANGUAGE_VERSION
from soteria.verification.dafny.plans import BACKEND_VERSION

from .data import load_cases, source_manifest
from .experiment import LIMITS, run_attempt, totals


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_paired(
    cases,
    data_dir,
    provider_factory,
    *,
    output,
    model,
    repeats=1,
    limits=LIMITS,
    attempt=run_attempt,
    metadata=None,
):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Repetitions must be positive")
    if output.exists():
        raise FileExistsError("Choose a new output path to preserve earlier measurements")
    report = {
        "benchmark_version": 1,
        "status": "running",
        "model": model,
        "measurement": "Provider-reported tokens, including failed attempts; no payload estimates",
        "scope": "Adapted tau2 airline database tasks with fixed user briefs and confirmation fixture; not official conversational tau2 scores. Host-supplied verified phases; no model plan generation.",
        "planned_attempts": 2 * repeats * len(cases),
        "source_sha256": source_manifest(data_dir),
        "limits": {
            key: value
            for key, value in asdict(limits).items()
            if key not in ("guidance", "retrieval", "feedback")
        }
        | {key: getattr(limits, key).maximum for key in ("guidance", "retrieval", "feedback")},
        "runtime_versions": {
            "language": LANGUAGE_VERSION,
            "compiler": COMPILER_VERSION,
            "dafny_backend": BACKEND_VERSION,
        },
        "python": platform.python_version(),
        "metadata": metadata or {},
        "attempts": [],
        "active_attempt": None,
        "totals": None,
    }
    metrics = []
    for repetition in range(repeats):
        for position, case in enumerate(cases):
            # Alternate pair order to avoid always warming caches for the same layout.
            layouts = (
                ("compact", "full_context")
                if (repetition + position) % 2 == 0
                else ("full_context", "compact")
            )
            for layout in layouts:
                identifier = f"{case.id}:{repetition}:{layout}"
                report["active_attempt"] = identifier
                write_report(output, report)
                try:
                    measured, row = attempt(
                        case,
                        data_dir,
                        layout,
                        provider_factory,
                        attempt_id=identifier,
                        limits=limits,
                    )
                except BaseException as exc:
                    report["status"] = "interrupted"
                    report["error"] = f"{type(exc).__name__}: {exc}"
                    write_report(output, report)
                    raise
                metrics.append((layout, measured))
                report["attempts"].append(row)
                report["active_attempt"] = None
                write_report(output, report)
    if source_manifest(data_dir) != report["source_sha256"]:
        report["status"] = "source_changed"
    else:
        report["status"], report["totals"] = "complete", totals(metrics)
    write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=50000)
    parser.add_argument("--turns", type=int, default=96)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    args = parser.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("Configure OPENAI_API_KEY in the local environment before a real-model run")
    cases = load_cases(args.data_dir)
    limits = replace(LIMITS, model_tokens=args.tokens, turns=args.turns)
    from openai import OpenAI

    with OpenAI(max_retries=0, timeout=120) as client:
        report = run_paired(
            cases,
            args.data_dir,
            lambda render: ResponsesProvider(
                client, args.model, render=render, max_output_tokens=args.max_output_tokens
            ),
            output=args.output,
            model=args.model,
            repeats=args.repeats,
            limits=limits,
            metadata={"openai_sdk": version("openai"), "max_output_tokens": args.max_output_tokens},
        )
    print(json.dumps({"status": report["status"], "totals": report["totals"]}, indent=2))


if __name__ == "__main__":
    main()
