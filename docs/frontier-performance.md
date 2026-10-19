# Frontier runtime profile

The [raw measurements](../benchmarks/results/frontier_profile.json) cover twelve
verified cases, with five fresh sessions per case. Every session retains all
initial alternatives, executes one actual tool call, and reaches one evidenced
accepting configuration with exact tracking coverage. There are no model calls.

The fixture fans out to 1, 8, 64, or 256 configurations. Branches offer either one
common action or eight distinct argument groups. Selecting an action advances
every compatible branch; their identical successors merge. In the 256-frontier,
eight-group case this prunes 224 incompatible interpretations and merges 32
compatible successors into one. Actual execution and history remain singular.

Medians with a 32 KiB result payload:

| Initial configurations | Distinct actions | Guidance tokens (estimated) | Tracking ms | Full call ms | Rendering ms | Peak traced Python KiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 113 | 5.17 | 12.69 | 0.41 | 155.7 |
| 8 | 1 | 113 | 18.03 | 25.41 | 1.12 | 156.2 |
| 64 | 1 | 113 | 121.41 | 128.95 | 6.88 | 249.5 |
| 256 | 1 | 113 | 475.51 | 483.10 | 25.52 | 700.9 |
| 64 | 8 | 244 | 23.98 | 31.40 | 6.95 | 156.1 |
| 256 | 8 | 246 | 85.96 | 93.40 | 25.96 | 174.1 |

Grouping holds the one-action prompt at 113 estimated tokens as the frontier
grows. Tracking still processes compatible configurations individually; the
eight-group cases require fewer successor computations after action selection.
These measurements support bounded prompt overhead for this fixture, not a
constant-time tracking claim. Empty-payload cases and all samples are retained
in the raw report. Verification requests took 1.44–5.70 seconds per case, including
generation and the Dafny process; proof time is excluded from runtime columns.

Tracking time is the sum of nonoverlapping `prepare` and `commit` cumulative
times under `cProfile`. Full-call time includes dispatch, contracts, policies,
and history. Both run with `tracemalloc` and profiler instrumentation enabled;
they are not uninstrumented latency estimates. Rendering is timed separately
without these profilers. Memory covers Python allocations during the mediated
call, including the result payload and profiling overhead. It excludes existing
plan/session allocations, native allocations, Dafny, and any model process.
Merge/prune counters are derived from this fixture's known convergent shape;
they are not general runtime instrumentation.

This run used Python 3.13.9 on Linux x86_64 and Dafny 4.10.0, language version 6,
compiler version 4, and backend version 5. Reproduce from the repository root:

```sh
python -m benchmarks.frontier_profile --output benchmarks/results/frontier_profile.json
```

The [payload evaluation](payload-evaluation.md) separately accounts for every
scripted attempt and its completion outcome. Neither study measures real-model
tokens or establishes the effect of compact context on agent task success.
