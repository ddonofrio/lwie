# SPLASH-04 · Serve multi-token prediction in the standard build

**Status.** Open · **Stage.** Review of the served default · **Scope.** Qwen3.5 plugin on Apple M5 Pro, greedy and sampled · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

The benchmark build measures 2.8× generation at 10K with the model's own head at fixed depth ([MTP-01](mtp-01.md)). The adaptive loop of [MTP-02](mtp-02.md) is absent from the plugin. A verification pass returns the tokens plain steps return, also under seeded sampling, so serving it preserves outputs. The full experiment record is in the [study note](../../modules/splash/speculation.md).

The device check narrowed that claim. Passes match plain steps only when both score a row with the same arithmetic. The matrix attention reader of [ATTN-02](attn-02.md) rounds queries to FP16. It serves passes of two rows or more from 2,048 positions, and plain steps use the exact chunked reader. One of three code requests at 9,313 prompt tokens diverged at output token 459. With a head, automatic selection now keeps the chunked reader.

## Evidence

Mac mini, Apple M5 Pro, 24 GB, macOS 27.2, 23 December 2026. Public SDK with the module defaults, context 102,400, profile sampler with a fixed seed unless noted. The control is the same build with `mtp_head=off`. The [replay example](../../sdk/examples/replay.rs) serves each request twice on one loaded model, before and after reset. OmniCoder-9B Q8_0 and the head match the [identity record](../../benchmarks/results/omnicoder-mtp-identity.json).

The prompts are new fixtures built from repository sources at `ea92652`, because the 10K prompts of the v0.0.1 report are absent from the repository. The rates below stand next to that report without being a rerun of it.

**Matched rounds.** Eight pairs in ABBA order, a fresh process per arm, one code prompt of 9,313 tokens, 1,024 output tokens, seed 7. Every output is equal.

| Visit | Plain, median | MTP, median | Mean ratio (95% interval) | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| First | 31.1 tokens/s | 78.8 tokens/s | 2.52× (2.50 to 2.55) | 2.48× |
| After reset | 31.1 tokens/s | 78.0 tokens/s | 2.51× (2.48 to 2.53) | 2.45× |

**Other lengths and texts.** Single pairs, both visits, every output equal.

| Prompt | Output | Ratio |
| --- | ---: | ---: |
| Code, 9,313 tokens, greedy and two seeds | 1,024 | 2.42× to 2.54× |
| Prose, 9,121 tokens, greedy and one seed | 1,024 | 1.58× to 1.74× |
| Code, 48,661 tokens | 384 | 1.97× to 1.99× |
| Code, 2,867 tokens | 512 | 1.72× to 1.75× |
| Questions and tool calls, 20 to 300 tokens | 200 to 1,024 | 1.83× to 2.73× |
| Same prompts, output of two tokens | 2 | 0.83× to 1.06× |

The short set covers greedy and sampled decoding, penalties, cancellation after 1, 2 and 40 tokens, tool calls with and without thinking, a multi-turn conversation and a full context. The final build matched plain steps in all 52 comparisons of that set.

**Acceptance.** On the matched code prompt the head had 315 of 636 proposals accepted and the text lookup 429 of 482.

**Time to first token.** In the rounds the first token arrived 2.7% later with the head (0.3% to 5.1%) and 4.0% later after reset (-1.5% to 9.7%). The two arms load the device differently before each prompt, so a second test equalized it: six adjacent pairs of processes, outputs of at most eight tokens. The difference was -0.01% (-0.26% to +0.24%) at 9,313 tokens. Eight more pairs, without the first request of each process, gave -0.3% (-1.0% to +0.3%) at 20 tokens, -0.3% (-1.0% to +0.3%) at 298 and +0.3% (-1.5% to +2.1%) at 2,867.

**First request after a load.** At 9,313 tokens it arrived 0.2% later with the head (-0.6% to +0.9%, six pairs). At 20 tokens it arrived 4.5% later (2.0% to 7.1%, eight pairs), about 12 ms once per load. The measured build prepared the head before it delivered the first token, so its first use fell inside this interval. The build now delivers the first token before that step, and its measurement is pending. This cost explains about 12 ms of the 190 ms seen in the rounds. The rest has no established cause: the arms load the device differently before each prompt.

**Prompt feed.** Feeding the head during the prompt raised the first token by 4.2%, 3.2% and 7.4% at those three lengths. It changed the generation rate by -5% to +12% against an empty head. The served path starts empty.

**Draft length.** A policy that prices attention by context matched the current one up to 9,313 tokens and lost 4% to 5% at 48,661. It is absent from the change.

**Memory.** Metal allocation at load grows from 13.17 GB to 14.01 GB: 0.77 GB for the head with its K/V cache and draft vocabulary, and the pass workspace. The estimate of 0.26 GB counted the tensors only.

- Record and plan: [Splash study, speculation.md](../../modules/splash/speculation.md)
- Issue [#27](https://github.com/ddonofrio/lwie/issues/27)
- Code: [plugin](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs), [delivery](../../modules/apple-m5-pro/qwen3.5/plugin/src/delivery.rs), [loop](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs)
- **Missing.** Context above 48,661 tokens, matched rounds for outputs of a few tokens, the conversation replay of the plan and the report's own prompts.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.
- 2026-12-23 · Implemented and measured on the device at the scope above: 2.5× on code at 9,313 tokens with equal outputs. Prose at that length gains 1.6× to 1.7×.

- 2026-12-23 · Reopened by peer review. The review found that a loaded head made `attention=legacy` fail and turned off the prompt reader that greedy prompts use from 49,152 to 98,304 tokens. The code now runs the prompt as the plain path does, accepts `legacy` for whole requests, serves outputs of one or two tokens with plain steps, and stops drafting past the output budget. Every figure above predates this change.

## Next step

Measure the revised build: greedy and sampled prompts of about 60,000, 75,000 and 100,000 tokens against `mtp_head=off`, matched rounds for outputs of two to eight tokens in milliseconds, the first request after a load, `attention=legacy`, and the output comparisons again. Confirm if every output is equal and each tested length gains. Otherwise limit drafting to the verified range. Two leads deserve their own entries: a matrix reader whose rows equal the chunked reader bit for bit, and feeding the head after the first token instead of before it.
