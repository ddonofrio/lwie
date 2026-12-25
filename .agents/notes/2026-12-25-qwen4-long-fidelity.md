# Measure Qwen4 after long prompts

Date: 2026-12-25

[Issue #92](https://github.com/ddonofrio/lwie/issues/92) asked for the fidelity, the memory and the times past 2,051 tokens. [The report](../../benchmarks/results/qwen4-long-context/README.md) has them, and [QWEN4-44](../investigations/qwen4-44.md) what stays open.

- **`plain_step score --after-prompt` takes the route of a reply**: the prompt pass reads the prompt, and passes of `--rows` read the rest, as Splash's `teacher-logits` does.
- **Each position keeps its own score**, so arms are compared in pairs. Texts of 1,024 tokens differ more among themselves than the arms do.
- **Four texts were too few at 32,000 tokens**: the pass and the miss there were smaller than the error. Twelve more, with a rule fixed before the run, gave clear passes.
- **The mark leans on the 256 tokens where Splash's two routes are the same.** A later comparison can leave them out, if it says so before the run.
- The times of the attention past 2,051 tokens were withdrawn in the journal and still stood as good in [its note](../../modules/apple-m5-pro/qwen4/attention.md#past-2051-tokens). They are marked there now.
