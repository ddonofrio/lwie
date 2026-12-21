# Fit the output limit within the context

An agent running subagents through LWIE received "Supply a nonempty prompt and fit the output limit within the context". The Qwen3.5 module rejected every request whose prompt plus requested output exceeded the capacity. Agents request a large fixed output limit on each turn, so a conversation failed while its prompt still fit. The message combined three causes and the HTTP code was the generic `invalid_request`.

[`output_budget`](../../module-api/src/lib.rs) now ends the output at the remaining context, and the reply finishes with `length`. A prompt longer than the context returns the OpenAI wording with both token counts. The [daemon](../../daemon/README.md#context-window) reports it as `context_length_exceeded`, which clients use to compact a conversation. Requests that already fit keep their output limit. The native MTP measurement still requires its full output budget.

Validation: the checks in `./scripts/check` on Linux. The [service test](../../scripts/service_test.py) failed before the change and covers both outcomes, with and without streaming. The Apple M5 Pro device run is pending.
