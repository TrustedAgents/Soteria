# Benchmarks

`benchmarks/` holds two complete τ² conversational domains, the runner that drives
them with a live model, and offline studies that need no model. None of it is a
runtime dependency of the library.

## The τ² domains

| Folder | Policy text | Tool contracts | Specifications | Procedures |
| --- | --- | --- | --- | --- |
| `tau2_airline/` | `policy.md` | `catalog.py` | `policies.py` | `plans.py` |
| `tau2_retail/` | `policy.md` | `catalog.py` | `policies.py` | `plans.py` |

`COVERAGE.md` in each folder maps every sentence of the domain policy to the
specification or contract that covers it, and says what is deliberately not
formalized. `normalization.py` projects native τ² results onto the catalog's
types without losing the native values, which are kept separately.
`benchmarks/tau2_domains.py` registers the domains for the runner.

The airline folder also holds the integration itself:

| Module | Role |
| --- | --- |
| `agent.py` | the τ² agent: verified plan segments, deterministic steps run automatically |
| `bridge.py` | external execution: verify segments, authorize each call once, correlate outcomes |
| `native.py` | the native τ² environment and read-only checks used by the plans |
| `transport.py` | chat-completion transports with exact request and response capture, no retries |
| `recording.py` | durable records of every attempt |
| `run.py` | freeze and run a base split |
| `evaluate.py` | offline utility and conformance from saved observations |
| `report.py`, `timeline.py` | read a saved run |

Tests are `tests/test_tau2_airline_*.py` and `tests/test_tau2_retail_*.py`. They
need the `tau2` package, its original data, and Dafny.

## Running live tasks

Live runs cost money. Before starting one, check whether replaying a saved run
answers the question (see [offline tools](#offline-tools)).

Requirements: Python 3.12, the native `tau2` package and `httpx`, Dafny 4.10 and
its .NET runtime, and a provider key in `.soteria/settings.json` or
`<PROVIDER>_API_KEY` (see "API keys" in the repository README).

A run is prepared once, into a new directory, then executed from the frozen copy:

```sh
PYTHONPATH=src python -m benchmarks.tau2_airline.run benchmarks/runs/RUN_ID --prepare \
    --domain airline --data-root PATH/TO/tau2-bench/data \
    --dafny PATH/TO/dafny --dotnet-root PATH/TO/dotnet \
    --provider portkey --model gpt-5.4-mini --no-temperature --tasks 1,7,8

cd benchmarks/runs/RUN_ID/source
PYTHONPATH=src:../native-src python -m benchmarks.tau2_airline.run .. --execute
```

Preparation freezes the Soteria source, the native package, the original data
and the configuration, and hashes them in `manifest.json`. It refuses uncommitted
changes unless `--uncommitted` is given, which marks the revision. Credentials
are never copied: `.soteria/` is ignored and request headers are not recorded.

Preparation options:

- `--domain airline|retail`
- `--provider openrouter|portkey` and `--model`. Portkey takes the ID its account
  routes; models that accept only their default temperature need `--no-temperature`.
- `--tasks 1,7,8`: a sample of the base split (default: all of it).
- `--subplans`: offer the whole procedure library to the agent (by default it
  knows only the read-only plans).
- `--review`: the planner checks a message before it is sent, against the
  records for a question and against the write's receipt for a report.
- `--continue-from RUN`: copy the attempts already started in an earlier run and
  run only the rest. Report the cohorts separately; they span source revisions.

Execution resumes unstarted tasks only; there are no automatic retries. A `STOP`
file in the run directory stops it at the next task boundary. HTTP errors, or
three consecutive task errors, stop the batch. Limits (steps, proof time, token
allowance per task, output cap) are recorded in `configuration.json`.

Each task directory holds the native simulation, the raw trajectory, final and
golden databases, usage, verification reports, checkpoints, and a journal with
the exact model requests and responses.

## Reading a run

```sh
PYTHONPATH=src python -m benchmarks.tau2_airline.report benchmarks/runs/RUN_ID
PYTHONPATH=src python -m benchmarks.tau2_airline.timeline benchmarks/runs/RUN_ID/tasks/7
PYTHONPATH=src python -m benchmarks.tau2_airline.evaluate benchmarks/runs/RUN_ID/tasks/7
```

- `report` gives outcomes (database match, conformance, utility), time split into
  model and proof, tokens and cost.
- `timeline` lists one attempt in order: each proposal with its verdict and the
  feedback the planner received, each call with the monitor's decision and the
  tool's outcome.
- `evaluate` regrades a task offline. Utility is agreement of the final database
  with the golden one; conformance rechecks every recorded call boundary against
  contracts and specifications. Missing evidence makes conformance unknown.

## Offline tools

None of these calls a model or a τ² tool.

| Command | Measures |
| --- | --- |
| `python -m benchmarks.proposal_replay RUN --output OUT.json` | re-verifies every plan proposal of a saved run against its recorded history with the current verifier, and compares verdicts and times |
| `python -m benchmarks.proof_latency --output OUT.json` | proof time of airline segments as the recorded history grows, and of certified procedure calls in each encoding |
| `python -m benchmarks.frontier_profile --output OUT.json` | runtime tracking work: frontier sizes, grouping, pruning, merging |
| `python -m benchmarks.guidance_payload --output OUT.json` | payload volume of compact guidance against full context, for scripted identical traces |
| `python -m benchmarks.tau2_diagnostics RUN OUT.json` | index of proof and enforcement evidence in a saved run |

Set `PYTHONPATH=src` when another `soteria` is installed. Committed results and
their write-ups are in `benchmarks/results/`.

`benchmarks/model_provider.py` is a `DecisionProvider` for the OpenAI Responses
API, used by the earlier library-plan studies. It records exact requests and raw
responses, counts all reported usage including unusable responses, and disables
SDK retries.
