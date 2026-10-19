# Controlled guidance payload evaluation

The [reproducible harness](../benchmarks/README.md) ran both layouts through the
same runtime and Dafny 4.10.0. The [raw report](../benchmarks/results/guidance_payload.json)
contains every attempt and a fingerprint of each actual tool trace. Source harness
commit: `99094ed`; this refreshed measurement uses runtime revision `96cc699`
and report format 2 (language 6, compiler 4, Dafny backend 5).

These are **estimated payload tokens**, using `ceil(UTF-8 bytes / 4)`. No model API
was called. The scripted policy has fixture knowledge and does not learn from the
prompt; this experiment measures payload volume and runtime outcome parity, not
model quality or billable-token savings.

| Evidence field per result | Layout | Input payload tokens | Output payload tokens | Conformant completions / attempts |
| --- | --- | ---: | ---: | ---: |
| Empty | Compact guidance | 2,649 | 814 | 3 / 4 |
| Empty | Full context | 11,617 | 814 | 3 / 4 |
| 32 KiB | Compact guidance | 2,785 | 814 | 3 / 4 |
| 32 KiB | Full context | 126,441 | 814 | 3 / 4 |

Across both evidence sizes, each layout processed eight attempts and 36 scripted
exchanges, with six conformant completions. The totals include unsuccessful tasks,
blocked proposals, plan repair, and evidence retrieval replies. Total estimated
payload tokens per conformant completion were **1,177** for compact guidance and
**23,281** for full context; unsuccessful attempts remain in the numerator.
Tool traces and completion outcomes matched for every pair, and no run reported
incomplete frontier coverage. Every case retrieved a 128-character evidence page
(or the empty page when the field was empty).

The full-context layout repeats the complete source plan, actual history, task,
current guidance, and feedback. The compact layout sends current bounded guidance
or a delta and the current feedback page. Both retain complete results internally
and check policies against full evidence. The experiment demonstrates that a large
unused evidence field need not dominate the exchanged guidance payload.

It excludes real model system prompts, retained conversation, SDK/tool-schema
overhead, cached-input accounting, and reasoning tokens. Tasks whose reasoning
needs more evidence will also incur more retrieval traffic. A real-model study
must measure those costs and task outcomes using full provider usage records;
this result does not establish a corresponding real-agent savings percentage.
