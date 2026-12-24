# Prepare the fidelity reference for Qwen4

[Issue #43](https://github.com/ddonofrio/lwie/issues/43) freezes the reference that every later Qwen4 check compares with. This change adds the [tool](../../benchmarks/fidelity.py) and the [protocol](../../benchmarks/qwen4-fidelity.md). The capture on the Mac follows in its own change, recorded in [QWEN4-11](../investigations/qwen4-11.md).

## Decisions

- **Both counts in one report.** The maintainer asked for the most lenient counting. The tool computes the first choice and the shared odds from the same logits and passes when either reaches 98%.
- **Full logits.** Any other count can be computed later without another run.
- **Short windows.** Splash's tool keeps a window's logits in memory, about 1 MB per position, beside a model that already fills the Mac. Windows of 256 positions keep that near 250 MB.
- **Every reply position once.** The tool accepts multiples of eight positions, so the first window starts up to seven tokens inside the prompt and those rows are dropped. Neighbouring windows share one position. The decode row stays and the prompt row measures the difference between both paths.
- **A window for the hidden rows.** The tool captures them only for the positions a window prefills. One more window at the end of each text prefills almost all of it.
- **Splash's own template and tokenizer** produce the token IDs, and the server's prompt count must agree.

The sampler's rule for equal logits and for the end of the nucleus was read in `runtime/metal/kernels/decode/sampling.metal` at `4250b866`: the lower ID comes first, and the nucleus ends at the first token that passes the threshold.

## Validation

The tests replace Splash's program with a small script that follows its file contract. They cover the window plan for every reply length from 9 to 59, the joined dump, the sampler's cuts, both ways to pass, the 98% limit and the refusals. No model ran.

The [review](https://github.com/ddonofrio/lwie/pull/66#pullrequestreview-6494189871) found that a long text would abort a capture of hidden rows partway, and that the disk check left out those files. The command now refuses such a text before it starts and counts the files.

The launch's K/V cache is int8, as the startup log and `/status` of the running server say (read during [issue #42](https://github.com/ddonofrio/lwie/issues/42)). The capture passes that format explicitly.

The texts are fixed by a rule set before any capture: for each of the four short prompts of the baseline, the first measured greedy reply that encodes to at least 1,024 tokens. The greedy replies of one prompt differ from each other, so the rule names one of them.
