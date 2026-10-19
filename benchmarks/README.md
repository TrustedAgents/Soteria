# Benchmark studies

The [frontier profile](../docs/frontier-performance.md) measures exact runtime
tracking, grouping, pruning, and merging independently of model calls:

```sh
python -m benchmarks.frontier_profile --output benchmarks/results/frontier_profile.json
```

## Guidance payload comparison

The [first report](../docs/payload-evaluation.md) records paired runtime outcomes
and estimated payload volumes, with the measurement scope stated explicitly.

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

The [airline port and run instructions](../docs/airline-evaluation.md) define a
fixed three-task comparison with original database grading and explicit dialogue
adaptations. The [optional model adapter](../docs/model-benchmarks.md) reports full
response usage, including unusable responses. It adds no SDK dependency to the
library. The [live results](../docs/airline-evaluation.md) retain every measured
attempt. The [offline evaluator and evidence bundle](../docs/offline-evaluation.md)
measure utility and conformance separately from saved trajectories, without
rerunning tasks. Missing usage stays explicit, and estimated and reported usage
are never combined into one ratio.
