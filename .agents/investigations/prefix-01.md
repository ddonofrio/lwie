# PREFIX-01 · Resume after a shared prompt prefix

**Status.** Confirmed · **Stage.** Used by default · **Scope.** Qwen3.5 plugin on Apple M5 Pro, one sequence, FP16 prefill · **Opened.** 2026-12-23

## Reason

The Splash study [SPLASH-01](splash-01.md) found that the plugin resets the model on every request. Issue [#30](https://github.com/ddonofrio/lwie/issues/30) asks for reuse of the shared prefix. An agent turn repeats its whole conversation on each call.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A 10K-token prompt costs about 7.5 s before the first token, derived from the [v0.0.1 report](../../benchmarks/results/omnicoder-m5-pro-v2/README.md). The follow-up request pays it again. |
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
| Decision | Three copies by default. A resumed 10,500-token prompt reaches its first token in 25% of the full time with equal outputs. With the head loaded, the peak stays under 1 GB above llama.cpp at every length measured, because fewer prompt blocks share an expansion. |

Prompt arithmetic depends on the block schedule, and the state after generated tokens comes from other kernels. A copy therefore serves only a prompt that runs the same blocks up to it, and only prompt blocks leave copies. The cost is that up to one block before the divergence is processed again.

Two limits follow from the single sequence. A short unrelated request between two turns replaces the prefix. A conversation that grows past 2,048 tokens changes block width and runs once in full. Reusing the narrower blocks would change the bits of the longer prompt. The loss is at most 2,048 positions, once per conversation, and prompts that start past that length never meet it. The served prediction head takes nothing from the prompt except the last position's hidden state, so a resumed prompt needs no copy of the head.

## Evidence

- Three copies and the template's points: [the chat example](../../sdk/examples/prefix_chat.rs), which also measures an unshared prompt that takes all three
- Plan and tests: [prefix.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefix.rs)
- Session: [native_prefix.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_prefix.rs) with two ignored device checks
- Encoded blocks: the trace tests in [prefill.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs)
- Raw data of the M5 Pro runs: `.build/prefix-evidence` in the maintainer's checkout
- **Missing.** The cause of the few milliseconds on unshared prompts, and a time for three blocks above 12,200 tokens that is free of drift.

## History

- 2026-12-23 · Opened with the record. The code and its device checks were written in the same change on a machine without Metal.
- 2026-12-23 · A review of the code asked for a stated noise budget, a control mode and a fixed cost for unshared prompts. The session now keeps the memory of dropped copies.
- 2026-12-23 · Blocks that share weight expansions interleave their layers, so each recurrent layer copies its state inside the block. The trace of dispatches shows every copy right after its own update.
- 2026-12-23 · Support for a head fed with the prompt was removed. The [served head](splash-04.md) uses the empty mode at every length.
- 2026-12-24 · **Outputs on the M5 Pro**, commit ec64c2d. A resumed prompt leaves the bits of a whole one in 22 cases, and in four more with the served head. Through the chat template, every output of a tool result, a new query, a new conversation with the same system block and an embedding in the middle equals the full run, greedy, sampled and without the head. `attention=legacy` reuses nothing and works. Greedy outputs over 256 tokens equal main at bdfc5a6 for prompts of 600, 2,600 and 10,000 tokens.
- 2026-12-24 · **Time to first token**, commit ec64c2d, head loaded, medians of mirrored pairs with `prefix_snapshots` 0 against 3:

  | Prompt after the earlier one | Whole | Resumed | Faster |
  |---|---|---|---|
  | 900 after 600 | 782 ms | 450 ms | 10 of 10 |
  | 2,600 after 1,800 | 1,915 ms | 1,914 ms, nothing reused | none |
  | 10,500 after 10,000 | 7,079 ms | 1,774 ms | 10 of 10 |
  | 97,500 after 97,000 | 93,045 ms | 2,277 ms | 2 of 2 |
  | Chat, tool result | 8,919 ms | 2,222 ms | 5 of 5 |
  | Chat, new query | 8,594 ms | 4,626 ms | 5 of 5 |
  | Chat, same system block | 5,577 ms | 4,316 ms | 5 of 5 |

  The 10,500-token prompt takes 25% of the full time, inside the prediction, also with the sampler and without the head. The case from 1,800 tokens changes block width: its first boundary with equal bits lies at 2,048, past the end of the earlier prompt.
- 2026-12-24 · **Prompts that share nothing.** At 10,000 tokens the median difference is -5.1 ms and the control's is -1.1 ms. One control pair moved 93 ms, more than the 38 ms of the noise budget, so the budget was not met and the control bounds only the median. In the chat example, three new copies cost +6.5 ms (+4.1 to +18.9) at 12,254 tokens and +5.5 ms (+2.0 to +8.2) at 8,138. All ten pairs are positive, while the control has both signs, with medians of +2.8 and -3.5 ms. A cost of a few milliseconds, about 0.1%, is likely. Generation speed shows no clear change.
- 2026-12-24 · **Reference for memory.** llama.cpp maps its weights. Its peak holds 9.66 GB of the file after another program has run (cold cache) and 9.81 GB after a run of its own. Compare every peak against the cold state, which is the lower one. The limit then holds in both.
- 2026-12-24 · **The first defaults passed the memory limit.** Commit ec64c2d, three copies, instrument and prompts of [SPLASH-02](splash-02.md): four shared blocks peak 1.019 GB above a cold llama.cpp at 9,313 tokens, and eight peak 1.108 GB above it at 97,452. The automatic count now selects fewer blocks when the head and three copies are loaded. A first range that ended at 12,288 tokens passed the limit by 13 MB at 12,500.
- 2026-12-24 · **Peak memory with the final counts**, commit b3a28d4, against a cold llama.cpp:

  | Prompt | Shared blocks | LWIE | llama.cpp | Difference |
  |---|---|---|---|---|
  | 7,168 | 4 | 14.845 GB | 13.853 GB | +0.992 GB |
  | 9,313 | 3 | 14.811 GB | 13.859 GB | +0.952 GB |
  | 24,000 | 3 | 14.812 GB | 13.893 GB | +0.919 GB |
  | 32,000 | 3 | 14.814 GB | 13.910 GB | +0.904 GB |
  | 97,452 | 6 | 15.027 GB | 14.053 GB | +0.974 GB |

  The row of 9,313 comes from commit 4423aad, which selects the same three blocks there. Most rows are one run each. llama.cpp moves by about 10 MB between cold runs, so 7,168 tokens lies closer to the limit than that movement.
- 2026-12-24 · **What the smaller counts cost.** Three blocks against four, eight mirrored pairs: +92 ms at 7,500 tokens (-34 to +169, 1.6%), +9 ms at 9,313 (-13 to +51) and +55 ms at 12,200 (-98 to +158). Four pairs at 16,000 (+5 ms, -76 to +327) and two at 32,000 (-80 and +927) are too noisy for a verdict. At most one or two more expansion rounds of about 75 ms are expected there. **Estimate.** At 97,452 tokens six blocks take 106.8 s, eight 106.6 s and one 110.2 s, two mirrored samples each. These times are about 15% above the earlier run at 97,000 tokens, so compare only within a round.
- 2026-12-24 · **Two copies instead of fewer blocks** would also fit, with 53 MB less, and lose more: the copy that is missing costs the prompts it serves 1.3 to 6.7 s, while a smaller count costs about 0.1 s.
- 2026-12-24 · **Outputs at the smaller counts.** With three copies held, automatic sharing and one block give equal greedy tokens at 7,500, 9,313, 12,200 (50 to 131 tokens, where the answers end) and 97,452 (64 tokens). The checks of resumed prompts pass again, 22 cases at 4423aad and the four with the head at b3a28d4.

## Next step

None planned. A copy for prompts that grow past 2,048 tokens would need a boundary that both block widths share with equal bits.
