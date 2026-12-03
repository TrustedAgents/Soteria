# Soteria developer manual

Soteria verifies an agent's plan before it runs, guides the agent through what
remains of the plan, and checks every tool call the agent actually makes. An
application describes its tools, reusable plans, policies and task types; Soteria
proves with Dafny that a plan meets the policies, then enforces the same policies
and the tools' contracts at runtime. The agent keeps its own reasoning loop and
chooses its own tool calls.

## Chapters

1. [Concepts and architecture](concepts.md): the pieces an application supplies,
   the life of a session, and how the packages fit together.
2. [Writing an application](authoring.md): tool catalogs, types, plans in
   restricted Python, contracts, policies, task types, decisions and sub-plans.
3. [Integrating with a host](host-integration.md): the engine, sessions, the call
   lifecycle, guidance, retrieval, completion, executors, checkpoints.
4. [Semantics](semantics.md): values and expressions, plan control flow, tracking
   actual calls against a plan, check outcomes, and what a proof covers.
5. [Evidence and provenance](evidence.md): checked argument derivations, freshness,
   and reconciling history with a trusted checker.
6. [The reference agent](reference-agent.md): the optional bounded agent loop, its
   decision protocol, plan selection and repair, limits and token accounting.
7. [Benchmarks](benchmarks.md): the τ² airline and retail ports, running and
   reading live runs, and the offline studies.

[AGENTS.md](../../AGENTS.md) at the repository root describes the repository
layout, code style, invariants and commit conventions.

## Quick start

Python 3.12 or newer. Dafny 4.10 for verification.

```sh
python -m pip install -e '.[dev]'
export SOTERIA_DAFNY=/path/to/dafny      # or put dafny on PATH
python -m examples.contact_workflow
python -m pytest
```

`examples/contact_workflow.py` is the smallest complete application: one lookup
tool, two delivery tools, a policy and a plan that looks up a contact and then
sends by email or SMS. It verifies the plan and executes in-memory fixture tools.
The other examples show more structure:

| Example | Shows |
| --- | --- |
| `examples/batch_audit` | separate modules per component, `foreach` over a bounded collection, full-history policies, checkpoint and replay |
| `examples/airline` | a shared catalog used by two task types, a modular cancellation procedure |
| `examples/filesystem` | writes into a temporary directory; completion requires a readback after the last write |

Each runs with `python -m examples.<name>` and has tests under `tests/`.
