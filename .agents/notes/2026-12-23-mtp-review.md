# Run prompts and short outputs as plain steps with a head loaded

Peer review of [multi-token prediction in the standard build](2026-12-23-serve-mtp.md) at `9edd8c2` found two defects and four gaps in its evidence. With a head, `attention=legacy` failed and greedy prompts lost the reader they use from 49,152 to 98,304 tokens.

- The [plugin](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs) consumes the prompt as it does without a head and delivers the first token before the head prepares.
- The [compute library](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs) accepts another attention reader for a whole sequence of plain steps. Passes refuse it.
- Requests for one or two tokens and with `attention=legacy` take plain steps. The [loop](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs) proposes only tokens that fit the remaining output budget.
- The [benchmark adapter](../../sdk/examples/benchmark.rs) measures the module default unless an arm pins `mtp_head`.

Validation: before the last edit, which delivers the first token earlier, 17 plugin tests and 109 compute tests passed, and Clippy passed in the standard and `bench-mtp` builds. The final code relies on CI until the device is free. Every device figure in the [journal entry](../investigations/splash-04.md) predates this change. The entry is open and lists the measurements to repeat.
