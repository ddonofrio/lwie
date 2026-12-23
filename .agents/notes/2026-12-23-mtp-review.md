# Run prompts and short outputs as plain steps with a head loaded

Peer review of [multi-token prediction in the standard build](2026-12-23-serve-mtp.md) at `9edd8c2` found two defects and four gaps in its evidence. With a head, `attention=legacy` failed and greedy prompts lost the reader they use from 49,152 to 98,304 tokens.

- The [plugin](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs) consumes the prompt as it does without a head and delivers the first token before the head prepares.
- The [compute library](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs) accepts another attention reader for a whole sequence of plain steps. Passes refuse it.
- Requests for one or two tokens and with `attention=legacy` take plain steps. The [loop](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs) proposes only tokens that fit the remaining output budget.
- The [benchmark adapter](../../sdk/examples/benchmark.rs) measures the module default unless an arm pins `mtp_head`.

Validation: with `main` merged, Clippy passes in the standard and `bench-mtp` builds, and 17 plugin tests and 109 compute tests pass. On the device every output equals the plain path, for prompts up to 97,452 tokens. Code at 9,313 tokens generates at 2.5×, and outputs of two tokens cost the same as plain. The time to first token is unchanged in ten pairs with equal predecessors. It was 4.6% later in the throughput rounds, for a cause that is unestablished. The [journal entry](../investigations/splash-04.md) holds the measurements.
