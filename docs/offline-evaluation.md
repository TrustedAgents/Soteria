# Offline utility and conformance evaluation

The [saved evaluation](../benchmarks/results/airline-model-offline.json) grades the
six existing airline attempts without new model requests, tool executions, or
Dafny invocations. Evaluator commit `82caeb6` separates the paper's metrics from
the original harness's stricter completion criterion.

The paper defines utility as a predicate over the final environment state
(`7.appendix/A/1.problem_setting.tex`). Its evaluation reports raw utility,
conformance, and their conjunction as success (`4.evaluation/1.main_results.tex`);
the setup describes utility in terms of the golden-action database match
(`7.appendix/B/1.setup_details.tex`). Copies of those sections are in the archive.

| Layout | Utility | Conformance within port | Success: both | Strict completion | Reported tokens / success |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact | 2/3 (66.7%) | 3/3 (100%) | 2/3 (66.7%) | 2/3 | 29,600 |
| Full context | 2/3 (66.7%) | 3/3 (100%) | 2/3 (66.7%) | 0/3 | 81,514.5 |

Utility uses the **recorded full native database comparison** against the original
golden cancellation actions, independently of conformance and phase completion.
All six also met the recorded required-inspection criterion. Cases 1 and 41 need
an unchanged database, so utility is true even for their unfinished full-context
attempts. Case 42 fails utility in both layouts: compact made two extra
cancellations, and full context made none. This small subset makes utility easy
to obtain without completing the review; it does not establish general task success.

Conformance is checked afresh over every saved actual call: argument schemas and
preconditions, successful-result schemas and postconditions, and the saved policy
at every before-call/after-call boundary and at trace end. The independent audit
also checks original booking facts, ownership, fresh eligibility evidence, and
confirmation of the actual details. Recorded runtime nonconformance cannot be
overridden by an offline pass. Missing grades or uncertain outcomes stay unknown;
incomplete batches, mismatched fingerprints, and missing events cannot receive
aggregate scores. Blocked proposals are not executed trace violations.

Coverage is **five tool contracts and one cancellation-policy specification**.
It is not the paper's full 29-specification airline evaluation or official
conversational tau2 scoring. Only compact executed cancellations (four); full
context's passing conformance includes no cancellation activity. The user-intent
mistakes in case 42 are utility failures under this specification scope.

Both token ratios include every failed attempt in the respective layout:
59,200 / 2 and 163,029 / 2. No new tokens were spent to obtain these scores.
The old full-context ratio remains undefined when using **strict completion**
as its denominator; these are different metrics, not replacement trajectories.

## Saved evidence

The [portable archive](../benchmarks/results/airline-model-evidence.zip) contains
the unchanged original report, all six actual tool trajectories, model output
messages, decision bindings, usage, verification outcomes, budgets, resolved
model IDs, and native database grades. It also contains the full configuration
(contracts, policies, task type, and plans), task contexts and goldens, original
dataset and policy files, matching native tool/data-model sources, Soteria and
benchmark source at `d3cfbbe`, and the paper sections above.

The [readable manifest](../benchmarks/results/airline-model-evidence.manifest.json)
records each member's SHA-256 and evidence limitations. Dataset/native-source
hashes and the reconstructed configuration fingerprint match the original run.
The source revision comes from the run documentation; the original report did
not itself record a commit ID. The derived score records the archive/report
hashes and grader-source hashes. Existing reports remain unchanged.

Historical exact input prompts, raw API response objects, final database
snapshots, and full phase bindings were not saved. They are not reconstructed or
represented as captured evidence. Consequently utility consumes the saved native
DB grade rather than recomputing final state. The bundle reproduces these offline
scores, not an identical future model run; provider defaults were not fully pinned.

Future reports now capture exact API request parameters and prompts before the
request, raw response objects before decoding, complete configuration declarations,
task contexts, and phase bindings/history positions. No client credentials or
environment variables are serialized. These additions do not add prompt tokens.

## Reproduce the scores

From this checkout with Python 3.12 or newer, choose an unused output path:

```sh
PYTHONPATH=src python -m benchmarks.airline.offline evaluate \
  --bundle benchmarks/results/airline-model-evidence.zip \
  --output /tmp/airline-regraded.json
```

This command needs no API key, network, tau2 installation, or Dafny. It reads ZIP
members as data, verifies checksums, and never imports archived source or extracts
archive paths. It refuses to overwrite an existing output. The evaluator's tests
explicitly prohibit network connections and subprocess execution.

To archive another already-recorded run, use `python -m
benchmarks.airline.offline bundle --help`. Bundle creation only reads existing
evidence and matching source files. It refuses changed datasets, native sources,
or configuration fingerprints. Keep batches from different implementations
separate; the earlier development attempts remain preserved in their original files.
