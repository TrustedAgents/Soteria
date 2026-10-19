# Soteria

Soteria is an embeddable library for Dafny plan verification,
plan-guided execution, and runtime enforcement of tool contracts and policies.
Applications supply independent tool catalogs, plan libraries, policy sets, and
task types. Existing agents retain their reasoning loops and tool selection.

The design is in [PLAN.md](PLAN.md). Component status and review checkpoints are
tracked in [docs/implementation.md](docs/implementation.md). Features are available
only when that checklist marks them implemented and tested.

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

The [extension authoring guide](docs/authoring.md) describes the public interfaces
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
It can [select registered plans and submit focused repairs](docs/planning.md)
without retransmitting an entire plan body. [Argument provenance](docs/provenance.md)
and [historical reconciliation](docs/historical-evidence.md) have explicit runtime
interfaces and documented coverage limits.
`soteria.telemetry.summarize` reports total tokens per conformant completion across
all attempts, including failures, and keeps estimates separate from reported usage.

The [controlled payload comparison](docs/payload-evaluation.md) records compact
and full-context exchanges under identical scripted task attempts. It measures
estimated payload volume; it does not claim real-model cost or quality improvements.
The [frontier profile](docs/frontier-performance.md) records measured tracking
costs and grouped prompt sizes. The [paired airline study](docs/airline-evaluation.md#live-results)
records complete provider usage: compact guidance finished two of three task
reviews, and full context finished zero under the same token allowance. The
[offline evaluation](docs/offline-evaluation.md) separately measures the paper's
metrics from saved evidence: both layouts have database utility 2/3 and conformance
3/3 within the ported policies and contracts. The reports include the failed
task, verification timeout, and task-adaptation limits.

This workspace initially contained an empty, read-only `.git` directory. Its local
commit history therefore uses a separate writable `.soteria-git/` directory:

```sh
git --git-dir=.soteria-git --work-tree=. log --oneline
git --git-dir=.soteria-git --work-tree=. status --short
git --git-dir=.soteria-git --work-tree=. show COMMIT
```

The metadata location is an environment accommodation, not a package requirement.
In a normal clone, use ordinary Git commands.
