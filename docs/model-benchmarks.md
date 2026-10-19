# Real-model benchmark adapter

`benchmarks.model_provider.ResponsesProvider` implements the public
`DecisionProvider` interface without adding an SDK dependency to Soteria. Supply
an OpenAI client and a model identifier. The adapter supports registered-plan
selection, typed decisions, action references, explicit calls, retrieval, and
completion. Free-form plan generation and state patches remain available through
the agent protocol but are not exposed by this benchmark adapter.

Each request sends a fresh rendered view and feedback. The default renderer uses
the reconstructed current view rather than a delta whose base the model has not
seen. It retains no conversation or previous-response chain. A benchmark can
supply its task brief and full-context comparison through the same rendering
callback. Retrieved pages remain available by reference; sending every past page
again is not implicit. Both layouts must use the same conversation strategy.

The adapter uses JSON mode and validates the command locally, rejecting unknown,
duplicate, or extra fields. JSON mode itself does not enforce a command schema;
incomplete responses and refusals require handling.
The JSON instruction is sent once as a developer input message, separately from
the rendered user data. The API's JSON-mode validation requires the instruction
in the input messages; the top-level `instructions` field alone was rejected in
the initial live run.
[OpenAI structured output guide](https://developers.openai.com/api/docs/guides/structured-outputs)

Responses can contain several assistant messages. The adapter decodes final
messages separately, ignores explicitly marked commentary, and coalesces repeated
identical commands into one decision. Conflicting commands, absent final messages,
refusals, and incomplete messages fail without execution. Equality preserves
distinct JSON booleans and integers. Message text and phases remain in the
benchmark report for diagnosis; all emitted tokens still count toward usage.
[OpenAI assistant message phases](https://developers.openai.com/api/docs/guides/deployment-checklist#set-up-the-assistant-phase-parameter)

The adapter now retains exact request parameters and rendered prompts before the
request, plus raw response objects before decoding. Failed requests retain the
request and exception type without serializing client credentials or error text.
These records are saved as `model_exchanges` for offline analysis. Historical
capture gaps are documented in the [offline evidence report](offline-evaluation.md).

Usage comes from the returned response, including all input, all output, and the
cached-input subset. It does not count visible text as a substitute for output
usage: generated reasoning and other non-visible tokens can contribute to that
total. [OpenAI token accounting guide](https://developers.openai.com/api/docs/guides/token-counting)
Unusable responses retain their reported usage through `ModelResponseError`.
Transport failures and absent usage stay unknown and prevent a fully accounted
efficiency ratio. SDK retries are disabled; the harness must record every retry
as a separate attempt if it chooses to retry.

The output cap is at most the remaining attempt allowance. Input tokens are
known after the response, so this is not a hard combined input/output spending
cap. The agent counts the full response and executes no returned decision if
that response exceeded the attempt limit. Requests disable silent truncation.
Credentials are read by the host-created SDK client, never saved in reports.

The adapter has offline regression tests for request formatting, message phases,
duplicate commands, and usage preservation. The [paired airline results](airline-evaluation.md#live-results)
retain every attempt's usage and distinguish task success from policy conformance.
