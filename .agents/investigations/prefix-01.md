# PREFIX-01 · Resume after a shared prompt prefix

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen3.5 plugin on Apple M5 Pro, one sequence, FP16 prefill · **Opened.** 2026-12-23

## Reason

The Splash study [SPLASH-01](splash-01.md) found that the plugin resets the model on every request. Issue [#30](https://github.com/ddonofrio/lwie/issues/30) asks for reuse of the shared prefix. An agent turn repeats its whole conversation on each call.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A 10K-token prompt costs about 7.5 s before the first token, derived from the [v0.0.1 report](../../benchmarks/results/omnicoder-m5-pro-v2/report.md). The follow-up request pays it again. |
| Mechanism | K/V slots are per position and survive in place. The 24 recurrent layers hold one state for the whole sequence, 52.7 MB together. A copy taken at the end of a full block lets a later prompt with the same IDs continue there. |
| Competing explanation | The follow-up's cost could lie outside the shared blocks: tokenization, allocation of the FP16 staging, or the final partial block. The reuse then saves less than the skipped share of the prompt. |
| Prediction | A 10,500-token prompt after a 10,000-token one resumes at 8,192 and processes 2,308 positions. Its first token arrives in 20% to 35% of the full time. A prompt that shares nothing pays up to three copies of 52.7 MB, under 5 ms together. The first one also allocates their memory, which later prompts use again. Memory grows by up to 158 MB when all three points differ. |
| Control | The same build with `prefix_snapshots` 0 |
| Inputs | OmniCoder-9B Q8_0, fixed IDs, greedy and the recommended sampler with a fixed seed, context 102,400 |
| Invariants | Recurrent states, K/V slots, scores and output IDs equal those of the whole prompt bit for bit. Requests without a shared prefix and generation speed stay within the noise budget. |
| Noise budget | Follow-up: at most 1 s at 10K, one fifth of the predicted saving of about 5 s. First token of an unshared prompt and generation speed: the largest absolute deviation of paired differences in the control run is at most 0.5%, about 38 ms at 10K, and the median paired difference of the comparison stays inside the figure that the control run records. |
| Falsifier | Any differing bit or ID, or a follow-up at 10K that saves under half of the full time to first token |
| Measurement | [The SDK example](../../sdk/examples/prefix.rs), ten mirrored pairs after a control-against-control run, greedy and sampled, on an idle machine. Lengths 600 to 900, 10,000 to 10,500, 1,800 to 2,600 and 100,000 to 100,500. Peak memory with the served head and three copies loaded, against stock llama.cpp with its prediction head on the same model and context |
| Memory budget | At most about 1 GB above that comparison, a limit the maintainer set on 2026-12-23. The served head reports about 0.84 GB and the copies add up to 0.16 GB over earlier LWIE, so the margin needs a measurement. A prompt that [shares weight expansions](splash-02.md) also holds its scratch while it runs, so measure the peak during a long prompt, with the instrument and lengths of that entry. It reports 0.84 GB above llama.cpp at 9,313 tokens without copies, so 1.00 GB is expected with three. If a length passes the limit, share between two blocks there and report the time it costs. |
| If a case loses | Look for a cheaper copy first: fewer points, or fewer bytes per point. If prompts of some lengths still lose more than they gain, take copies only from the length where the gain repeats. Reject the line only when neither works. |
| Decision | Pending |

Prompt arithmetic depends on the block schedule, and the state after generated tokens comes from other kernels. A copy therefore serves only a prompt that runs the same blocks up to it, and only prompt blocks leave copies. The cost is that up to one block before the divergence is processed again.

Two limits follow from the single sequence. A short unrelated request between two turns replaces the prefix. A conversation that grows past 2,048 tokens changes block width and runs once in full. Reusing the narrower blocks would change the bits of the longer prompt. The loss is at most 2,048 positions, once per conversation, and prompts that start past that length never meet it. The served prediction head takes nothing from the prompt except the last position's hidden state, so a resumed prompt needs no copy of the head.

## Evidence

- Three copies and the template's points: [the chat example](../../sdk/examples/prefix_chat.rs), which also measures an unshared prompt that takes all three
- Plan and tests: [prefix.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefix.rs)
- Session: [native_prefix.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_prefix.rs) with two ignored device checks
- Encoded blocks: the trace tests in [prefill.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs)
- **Missing.** Every device check and measurement.
- **Default.** The maintainer's rule is that a measured improvement is on by default. Three copies stay the default if the measurements meet the invariants above.

## History

- 2026-12-23 · Opened with the record. The code and its device checks were written in the same change on a machine without Metal.
- 2026-12-23 · A review of the code asked for a stated noise budget, a control mode and a fixed cost for unshared prompts. The session now keeps the memory of dropped copies.
- 2026-12-23 · Blocks that share weight expansions interleave their layers, so each recurrent layer copies its state inside the block. The trace of dispatches shows every copy right after its own update.
- 2026-12-23 · Support for a head fed with the prompt was removed. The [served head](splash-04.md) uses the empty mode at every length.

## Next step

Run the device checks and the SDK comparison on the M5 Pro with the [served prediction head](splash-04.md) and without it.
