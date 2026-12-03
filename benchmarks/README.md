# Benchmark studies

How to run and read these is in the
[developer manual's benchmarks chapter](../docs/dev-manual/benchmarks.md).

## Formal specifications of the τ² domains

| Folder | Policy | Tool contracts | Specifications | Procedures | Runner |
| --- | --- | --- | --- | --- | --- |
| `tau2_airline/` | `policy.md` | `catalog.py` | `policies.py`, 22 entries | `plans.py`, 2 observation plans and 8 procedures | Yes |
| `tau2_retail/` | `policy.md` | `catalog.py` | `policies.py`, 23 entries | `plans.py`, 7 procedures | Yes (`--domain retail`) |

`COVERAGE.md` in each folder maps every sentence of the policy to the entry or
contract that covers it, and lists what was removed from and added to the
prototype's sets (29 and 36 entries). The tests are `tests/test_tau2_airline_*.py`
and `tests/test_tau2_retail_*.py`; they need Dafny 4.10 and, for the checks against
the original data, the τ² package.

The frontier profile measures exact runtime tracking, grouping, pruning, and
merging independently of model calls:

```sh
python -m benchmarks.frontier_profile --output benchmarks/results/frontier_profile.json
```

The proof latency study verifies one airline cancellation segment against growing
recorded histories, with and without folding recorded rows into constants. It also
verifies segments that invoke a certified library procedure, in three encodings:
through the procedure's trace contract, with its calls hidden, and inlined. It
needs Dafny 4.10 and calls no model or airline tool (set `PYTHONPATH=src` if
another `soteria` is installed):

```sh
python -m benchmarks.proof_latency --output benchmarks/results/proof-latency.json
```

## Guidance payload comparison

Run from the repository root with Soteria installed and Dafny 4.10 available:

```sh
python -m benchmarks.guidance_payload --output benchmarks/results/guidance_payload.json
```

The paired runs use the same batch-audit application, corrected runtime,
policies, decision script, rendering budget, and six-turn limit. Each pair must
produce identical actual tool traces and completion outcomes. Verified plans
use the real Dafny backend. The test suite substitutes a labeled test runner to
validate the accounting independently of solver availability.

Four cases run with both empty and 32 KiB evidence fields: successful execution,
a rejected call followed by recovery, disapproval preventing completion, and an
invalid plan followed by repair. Every case requests one explicit evidence page.
The report retains every attempt, including the unsuccessful ones. It counts
input and output payloads for every scripted exchange, including proposals,
repairs, and retrieval replies, using `ceil(UTF-8 bytes / 4)`.

The compact layout sends bounded guidance/deltas and the current feedback page.
The comparison layout sends the full task, source plan, actual history, current
guidance, and feedback. Both use the same action references. Complete evidence
remains inside the runtime in both cases; policies and contracts check full values.

This measures payload volume for prescribed traces. The script has fixture
knowledge and does not call a model or learn from either prompt layout. Its
success rate is a runtime outcome check, not model-quality evidence. Real system
prompts, retained conversation, SDK/tool schemas, caching, and reasoning tokens
are outside this experiment. Consequently its numbers must not be presented as
measured billable-token savings or expected real-agent success rates.

## Real-model task ports

An earlier fixed three-task airline comparison with original database grading has
been superseded by the full port in `tau2_airline/`; its code was removed, and its
saved results remain in `results/airline-model*.json`. The optional model adapter
(`model_provider.py`) reports full response usage, including unusable responses,
and adds no SDK dependency to the library. Missing usage stays explicit, and
estimated and reported usage are never combined into one ratio.
