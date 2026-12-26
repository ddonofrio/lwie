# Price a Qwen4 row by the length of its text

Issue [#189](https://github.com/ddonofrio/lwie/issues/189). The speculation loop checked as many rows at 97,000 tokens as at 1,000, although a row costs more there.

## Decision

- **`Costs::at`** adds to each row after the first what the length of the text costs, from the length at the start of the reply. It reads no clock, so a seed still repeats its reply.
- **The learned factor may rise further.** Its limit compared a cycle with the table's time for the whole cycle, whose first row is most of it. So the factor stayed near 1. The limit now leaves out the first row.
- **Missing experts stay out of the table.** They depend on the text and on the store, and the learned factor sees them.

## Validation and open work

[Host tests](../../modules/apple-m5-pro/qwen4/compute/tests/speculation.rs) cover both, and the one of the factor failed before the change. By the replay of issue #121, both together give 2.7% more speed at 97,000 tokens when sampling, 0.7% at 32,000 and nothing at 1,000. Its texts are short, so the acceptance in a long context is unknown.

The times of the table are provisional. `long_context --rows` takes them on the Mac, and has yet to run.
