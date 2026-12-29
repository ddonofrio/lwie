# Splash study

> **Speeds on this page are provisional.** [Why](../../benchmarks/results/README.md#speed-is-being-measured-again)

This study answers [issue #21](https://github.com/ddonofrio/lwie/issues/21). It compares LWIE with [Splash][splash] and gives each candidate technique a verdict, a hypothesis record and an implementation plan. An implementer can start from these notes with the pinned sources open.

**Numbers come from reading code and published reports unless a note marks them as measured.** The study ran on a machine without the model or the M5 Pro. Each note marks derived figures as estimates and names the measurement that confirms or refutes them. Follow the [research method](../research.md) before changing an execution path.

| Pinned source | Revision |
| --- | --- |
| LWIE | `ea926523a3feeb57509998c94b5723f9ba70bbd6` |
| Splash 1.9.1 | `4250b8664936b2cfb21d556bea517c9dfe1961a8` |
| LWIE measurements | [v0.0.1 study](../../benchmarks/results/omnicoder-m5-pro-v2/README.md) |

## Verdicts

| ID | Candidate | Qwen3.5 verdict | Reason in one line | Note |
| --- | --- | --- | --- | --- |
| SPLASH-04 | Multi-token prediction in the service | **Adopted** | Served by default since 0.3.0-alpha when the prediction head is beside the model. The [journal entry](../../.agents/investigations/splash-04.md) holds the measurements. | [Speculation](speculation.md) |
| SPLASH-02b | Int8 prompt operands for Q8_0 | **Rejected** | It rounds activations, and 3 of 10 output comparisons on the M5 Pro changed a token. | [Prefill](prefill.md#what-the-device-showed) |
| SPLASH-02a | Decode weights in registers during prefill | **Replaced** | The exact product is slower in wide blocks. Sharing one expansion between prompt blocks removes most of the staging instead. | [Prefill](prefill.md#what-the-device-showed) |
| SPLASH-07 | GPU-ordered weights for every projection | **Open, better shapes on for two rows** | Measured bound of 1.4% to 2.9% of the projection time in passes of 1 to 4 positions. The tiled layout reads no faster than GGUF order in passes of 4. | [Weight layout](weight-layout.md) |
| SPLASH-03 | 8-bit K/V cache | **Open for long contexts** | The cache takes 4.4% of a plain step at 10K and 30.6% at 100K, and int8 returns at most half. It changes output scores. | [K/V cache](kv-cache.md) |
| SPLASH-05 | Experts and n-gram table between RAM and SSD | **Postpone to a Qwen4 module** | Qwen3.5-9B is dense. The technique is required for Qwen4-35B-A3B on 24 GB. | [Qwen4](qwen4.md) |
| SPLASH-06 | DFlash draft model instead of the MTP head | **Postpone** | A Qwen3.5-9B DFlash draft exists. It costs about 2 GB and new kernels. Serve the existing head first. | [Speculation](speculation.md) |

The [investigation journal](../../.agents/investigations/README.md) holds one entry per ID. SPLASH-01 there is this study as a whole.

Read [where the time goes](baseline.md) first. It derives the bounds the verdicts rest on.

## What Splash does that LWIE lacks, beyond the issue

The reading surfaced three techniques outside the five candidates. Each one needs its own hypothesis record before work starts.

- **Prefix reuse.** Splash keeps K/V pages and recurrent states at replay points and resumes a follow-up turn from them ([internals, replay points][replay]). The LWIE module resets the model on every request ([plugin](../apple-m5-pro/qwen3.5/plugin/src/metal.rs)). A 10K-token agent turn pays about 7.5 s of prompt time again on each call. This is the largest request-level cost that no issue tracks.
- **Neural Engine prompt split.** Splash runs part of the feed-forward work of a prompt on the Neural Engine ([internals][ane]). LWIE splits 10% to 28% of selected projection rows to the CPU ([hybrid prefill](../apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs)).
- **Measured step costs.** Splash times each decode step class at start and chooses how many proposals to verify from those times and an online acceptance model ([drafts][drafts]). LWIE uses constants measured once ([`PASS_COST`](../apple-m5-pro/qwen3.5/compute/src/speculate.rs)).

## What LWIE does that Splash lacks

Splash scores the whole vocabulary for the target on every verified row. Its draft reads a fixed subset of the head by script ([drafts][drafts]). LWIE's [exact vocabulary selection](../apple-m5-pro/qwen3.5/compute/src/vocab_prune.rs) reads the high planes, bounds every row and scores only possible winners. The [Qwen4 note](qwen4.md#vocabulary-selection) records what that technique needs on a 4-bit head.

## License

Splash is Apache-2.0. Its [third-party notices][notices] cover llama.cpp tables and decoding (MIT) and other material. LWIE is AGPL-3.0-only. Apache-2.0 code can enter an AGPL-3.0 work when the copy keeps the copyright, the license text and a statement of changes. These notes describe techniques and cite sources. They copy no Splash code. A change that copies or translates a Splash kernel adds the Apache-2.0 text, the Splash attribution and the applicable third-party notice in the same commit.

[splash]: https://github.com/incoai/splash/tree/4250b8664936b2cfb21d556bea517c9dfe1961a8
[replay]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/internals.md#replay-points-and-checkpoints
[ane]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/internals.md#neural-engine-prefill
[drafts]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/models.md#drafts
[notices]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/THIRD_PARTY_NOTICES
