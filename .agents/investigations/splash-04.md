# SPLASH-04 · Serve multi-token prediction in the standard build

**Status.** Confirmed · **Stage.** Served by default · **Scope.** Qwen3.5 plugin on Apple M5 Pro, greedy and sampled · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

The benchmark build measures 2.8× generation at 10K with the model's own head at fixed depth ([MTP-01](mtp-01.md)). The adaptive loop of [MTP-02](mtp-02.md) is absent from the plugin. A verification pass returns the tokens plain steps return, also under seeded sampling, so serving it preserves outputs. The full experiment record is in the [study note](../../modules/splash/speculation.md).

The device check narrowed that claim. Passes match plain steps only when both score a row with the same arithmetic. The matrix attention reader of [ATTN-02](attn-02.md) rounds queries to FP16. It serves passes of two rows or more from 2,048 positions, and plain steps use the exact chunked reader. One of three code requests at 9,313 prompt tokens diverged at output token 459. With a head, automatic selection now keeps the chunked reader.

## Evidence

Mac mini, Apple M5 Pro, 24 GB, macOS 27.2, 23 December 2026. Public SDK with the module defaults, context 102,400, profile sampler with a fixed seed unless noted. The control is the same build with `mtp_head=off`. The [replay example](../../sdk/examples/replay.rs) serves each request twice on one loaded model, before and after reset. OmniCoder-9B Q8_0 and the head match the [identity record](../../benchmarks/results/omnicoder-mtp-identity.json).

The prompts are new fixtures built from repository sources at `ea92652`, because the 10K prompts of the v0.0.1 report are absent from the repository. The rates below stand next to that report without being a rerun of it. Build A is `9edd8c2`. Build B is `3eeeb9b`, the revision after peer review.

**Matched rounds.** Build A, eight pairs in ABBA order, a fresh process per arm, one code prompt of 9,313 tokens, 1,024 output tokens, seed 7. Every output is equal.

| Visit | Plain, median | MTP, median | Mean ratio (95% interval) | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| First | 31.1 tokens/s | 78.8 tokens/s | 2.52× (2.50 to 2.55) | 2.48× |
| After reset | 31.1 tokens/s | 78.0 tokens/s | 2.51× (2.48 to 2.53) | 2.45× |

Build B, four pairs of the same request: 31.7 to 79.9 tokens/s, 2.52× (2.50 to 2.54), and 2.50× after reset (2.47 to 2.53). Every output is equal.

**Other lengths and texts.** Build A, single pairs, both visits, every output equal.

| Prompt | Output | Ratio |
| --- | ---: | ---: |
| Code, 9,313 tokens, greedy and two seeds | 1,024 | 2.42× to 2.54× |
| Prose, 9,121 tokens, greedy and one seed | 1,024 | 1.58× to 1.74× |
| Code, 48,661 tokens | 384 | 1.97× to 1.99× |
| Code, 2,867 tokens | 512 | 1.72× to 1.75× |
| Questions and tool calls, 20 to 300 tokens | 200 to 1,024 | 1.83× to 2.73× |
| Same prompts, output of two tokens | 2 | 0.83× to 1.06× |

**Long prompts.** Build B, code, 384 output tokens, one process per arm, each request before and after reset. Every output is equal.

| Prompt | Greedy | Seed 7 |
| --- | ---: | ---: |
| 60,043 tokens | 3.17× and 3.22× | 3.19× and 3.23× |
| 74,301 tokens | 3.01× and 3.01× | 1.59× and 1.62× |
| 97,452 tokens | 2.89× and 2.93× | 1.70× and 1.70× |

The spread follows the text: the outputs near 3× repeat long passages of the prompt, which the lookup proposes. The first token arrived between 11.8% earlier and 1.6% later with the head. One process per arm leaves machine drift in that range.

**Short outputs.** Build B, eight ABBA pairs of processes, six seeds and two visits each, time of the whole request against plain. Every output is equal.

| Output | Difference (95% interval) |
| --- | ---: |
| 2 tokens | +0.4 ms (-0.7 to +1.4) |
| 3 tokens | -24.5 ms (-26.1 to -22.9) |
| 4 tokens | -53.3 ms (-54.5 to -52.0) |
| 8 tokens | -136.1 ms (-138.1 to -134.2) |

Four pairs of plain against plain gave means between -0.5 ms and +0.8 ms, with intervals up to 8.6 ms wide on each side.

**Other settings.** Build B with the head and `attention=legacy` returns the plain output at the plain rate. With `prefill=scalar` it returns the plain output at 1.82× to 1.86×.

The short set covers greedy and sampled decoding, penalties, cancellation after 1, 2 and 40 tokens, tool calls with and without thinking, a multi-turn conversation and a full context. Build A matched plain steps in all 52 comparisons of that set. Build B matched them again in the 40 comparisons of its edge, short, code and prose fixtures.

**Acceptance.** On the matched code prompt the head had 315 of 636 proposals accepted and the text lookup 429 of 482.

**Time to first token.** With an equal predecessor the head adds no measurable delay. Build B, code prompt of 9,313 tokens, a fresh process per arm, alternating order. The same generation run precedes both arms, and the request stops after two tokens. Every output is equal.

| Run before both arms | Pairs | First visit | After reset |
| --- | ---: | ---: | ---: |
| MTP, 1,024 tokens twice | 6 | -0.4% (-2.1% to +1.4%) | -0.5% (-2.6% to +1.7%) |
| Plain, 1,024 tokens twice | 4 | -1.3% (-5.1% to +2.6%) | -1.6% (-5.0% to +2.0%) |
| Both | 10 | -0.8% (-2.1% to +0.6%) | -0.9% (-2.4% to +0.6%) |

Earlier pairs of build A with outputs of at most eight tokens agree: -0.01% (-0.26% to +0.24%) at 9,313 tokens, -0.3% (-1.0% to +0.3%) at 20, -0.3% (-1.0% to +0.3%) at 298 and +0.3% (-1.5% to +2.1%) at 2,867. The last three exclude the first request of each process.

The throughput rounds disagree. There the first token arrived 4.6% later with the head in build B (0.0% to 9.4%, four pairs) and 2.7% later in build A (0.3% to 5.1%, eight pairs). The first visit was later in 11 of 12 pairs. The cause is unestablished:

- Prompt allocation takes about 0.06 ms in both arms, and GPU busy time is equal in two profiled pairs.
- Predecessor length has no visible effect. Plain requests after a long plain run against a short one differ by -0.1% (-2.9% to +2.8%, four pairs).
- The prompt took a median of 6,669 ms after MTP runs and 6,919 ms after plain runs, both arms pooled. The two groups ran at different times, so time and predecessor are confounded.

Measure time to first token with an equal predecessor for both arms and a request cut after its first tokens. Throughput rounds serve the generation rate.

**First request after a load.** Build A prepared the head before it delivered the first token. On a 20-token prompt that request arrived 4.5% later (2.0% to 7.1%, eight pairs), about 12 ms once per load. Build B delivers the token first: +1.9 ms (-2.2 to +6.0, eight pairs). Plain against plain gave +1.9 ms (-2.7 to +6.6, four pairs).

**Prompt feed.** Feeding the head during the prompt raised the first token by 4.2%, 3.2% and 7.4% at those three lengths. It changed the generation rate by -5% to +12% against an empty head. The served path starts empty.

**Draft length.** A policy that prices attention by context matched the current one up to 9,313 tokens and lost 4% to 5% at 48,661. It is absent from the change.

**Memory.** Metal allocation at load grows from 13.17 GB to 14.01 GB: 0.77 GB for the head with its K/V cache and draft vocabulary, and the pass workspace. The estimate of 0.26 GB counted the tensors only.

- Record and plan: [Splash study, speculation.md](../../modules/splash/speculation.md)
- Issue [#27](https://github.com/ddonofrio/lwie/issues/27)
- Code: [plugin](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs), [delivery](../../modules/apple-m5-pro/qwen3.5/plugin/src/delivery.rs), [loop](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs)
- **Missing.** The conversation replay of the plan and the report's own prompts.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.
- 2026-12-23 · Implemented and measured on the device at the scope above: 2.5× on code at 9,313 tokens with equal outputs. Prose at that length gains 1.6× to 1.7×.
- 2026-12-23 · Reopened by peer review. The review found that a loaded head made `attention=legacy` fail and turned off the prompt reader that greedy prompts use from 49,152 to 98,304 tokens. The code now runs the prompt as the plain path does, accepts `legacy` for whole requests, serves outputs of one or two tokens with plain steps, and stops drafting past the output budget.
- 2026-12-23 · Repeated on the revised build, with prompts up to 97,452 tokens and outputs from two tokens. Every output is equal and every tested length from three output tokens gains. The time to first token in matched rounds stayed open.
- 2026-12-23 · Confirmed at the scope above. Ten pairs with equal predecessors bound the growth of the time to first token at 0.6%, against a limit of 2%. The later first token of the throughput rounds keeps an unestablished cause.
- 2026-12-29 · With a head, positions from 3,000 on take the matrix reader again, in plain steps as well as in passes ([ATTN-04](attn-04.md)). The code request with seed 7 then leaves the reply recorded here at token 459, which the maintainer accepted.

## Next step

None is required. Two leads deserve their own entries: a matrix reader whose rows equal the chunked reader bit for bit, and feeding the head after the first token instead of before it.
