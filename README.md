# Soteria

Soteria is an embeddable library for Dafny plan verification,
plan-guided execution, and runtime enforcement of tool contracts and policies.
Applications supply independent tool catalogs, plan libraries, policy sets, and
task types. Existing agents retain their reasoning loops and tool selection.

The [developer manual](docs/dev-manual/README.md) explains the concepts and
interfaces. [AGENTS.md](AGENTS.md) describes the repository layout, code style,
and conventions for contributors.

Development requires Python 3.12 or newer:

```sh
python -m pip install -e '.[dev]'
python -m pytest
ruff check .
ruff format --check .
```

Dafny integration tests use Dafny 4.10 from `PATH` or `SOTERIA_DAFNY`; tests requiring
it report an explicit skip when it is unavailable. The Python semantic
core has no runtime dependencies on solver bindings, model SDKs, or agent frameworks.

Run the first complete application example:

```sh
python -m examples.contact_workflow
```

[The contact example](examples/contact_workflow.py) defines its own tool catalog,
plan library, policy set, and task type. It verifies a lookup followed by either
email or SMS, then executes in-memory fixture tools through `Soteria.execute`.
No actual messages are sent. Tests also exercise a host that owns tool execution:

```python
session = engine.start_session(task_type=task.id, context=task_inputs)
artifact = session.verify(plan, plan_inputs)
session.install_plan(artifact, plan_inputs)  # Rejects unproved or stale artifacts.
authorization = session.before_call(request)
if authorization.allowed:
    outcome = host_execute(authorization.ticket.request)
    session.after_call(authorization.ticket, outcome)
completion = session.before_finish()
# Report task completion only when completion.allowed is true.
```

The [authoring chapter](docs/dev-manual/authoring.md) describes the public interfaces
and restricted Python syntax. `python -m examples.batch_audit` runs a second
application with separate extension modules, bounded iteration over duplicate
items, full-history policies, and checkpoint replay.

`python -m examples.airline` runs modular reservation cancellation, with a shared
catalog also used by a separate inspection task. `python -m examples.filesystem`
writes into a temporary directory and requires readback after the final write.
Both examples verify with Dafny and have negative policy and completion tests.

The host must mediate every relevant tool call and honor rejected authorizations.
Tool contracts are assumptions in the static proof and are checked again at
runtime. `install_unverified_plan` is a separate, explicit admission path for
structurally valid guidance that has no full static proof.

Agents can request `session.guidance(budget=1024, cursor=previous_cursor)` and
select a proposed action with `session.action_request(action_id, call_id, cursor)`.
The latter reconstructs full arguments internally and still needs normal
authorization. Oversized guidance returns explicit references; use
`session.retrieve(reference, cursor=cursor, path=(...))` for selected fields or
explicit pages. Pass a `TokenBudget` with the model's tokenizer for an exact
rendering budget; the default uses a documented byte-based estimate.
Decision actions include their description and result type within that budget,
with a reference to the complete specification. They require an explicit result
submission; selecting a tool action cannot supply a decision value.

The optional `soteria.agent.Agent` provides a bounded reference loop around these
same interfaces. Supply a `DecisionProvider` that returns typed decisions and
usage records; model SDKs and prompts remain in that adapter. The loop verifies
replans, honors runtime blocks, and checks completion without an extra model call.
It can [select registered plans and submit focused repairs](docs/dev-manual/reference-agent.md)
without retransmitting an entire plan body. [Argument provenance](docs/dev-manual/evidence.md)
and [historical reconciliation](docs/dev-manual/evidence.md#historical-evidence) have
explicit runtime interfaces and documented coverage limits.
`soteria.telemetry.summarize` reports total tokens per conformant completion across
all attempts, including failures, and keeps estimates separate from reported usage.

[Benchmarks](docs/dev-manual/benchmarks.md) describes the τ² airline and retail
ports, how to run and read live runs, and the offline studies. The full GPT-5.4
mini Portkey runs record verified plans, runtime checks, native rewards and final
database comparisons for both conversational domains:
[50 airline tasks](benchmarks/results/tau2-airline-portkey-full-20261125/README.md) ·
[114 retail tasks](benchmarks/results/tau2-retail-portkey-full-20261125/README.md)

## API keys

Soteria never calls a model itself; a host builds its own client. `soteria.settings`
is where a host finds the key for it. `api_key("portkey")` returns the first of:

1. the `value=` the caller passes;
2. the settings file, when one exists: the variable named by
   `providers.<provider>.api_key_env`, then `providers.<provider>.api_key`;
3. the environment variable `<PROVIDER>_API_KEY`, here `PORTKEY_API_KEY`.

`connection("portkey")` returns the key with the entry's optional `base_url` and
`extra_headers` (a gateway's routing headers). The settings file is
`$SOTERIA_SETTINGS`, else the nearest `.soteria/settings.json` at or above the
working directory. To set one up:

```sh
cp .soteria/settings.template.json .soteria/settings.json
chmod 600 .soteria/settings.json     # then put the key in it
PYTHONPATH=src python -m soteria.settings openrouter   # says where the key comes from
```

`.soteria/` is ignored by Git except for the template. A key is not taken from a
file that other users can read, and no error or printout contains a key.
