# SPLASH-04 and SPLASH-06 · Several tokens per pass

> **Speeds on this page are provisional.** [Why](../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the Splash study](README.md)

**SPLASH-04, serve multi-token prediction: adopt first.** It is the largest measured gain in the repository and the standard build leaves it unused.

**SPLASH-06, DFlash draft model: postpone.** Reopen it after SPLASH-04 is served, with the acceptance and cost figures that work produces.

## Why this is first

The [baseline](baseline.md#generation) shows plain decode at about 84% of the memory limit. One pass over the weights can verify several positions for little more than one: the [pass costs](../apple-m5-pro/qwen3.5/compute/src/speculate.rs) are 1.00, 1.09, 1.13, 1.18, 1.27 and 1.60 plain steps for 1, 2, 4, 5, 6 and 8 positions.

The [v0.0.1 study](../../benchmarks/results/omnicoder-m5-pro-v2/README.md) measured this with the model's own prediction head at a fixed depth of four:

| Workload, first use | Plain | MTP | Ratio |
| --- | ---: | ---: | ---: |
| Generation at 10K | 31.25 tokens/s | 88.6 tokens/s | 2.8× |
| Generation at 110K | 22.04 tokens/s | 69.98 tokens/s | 3.2× |
| Accepted proposals, code | | 6,544 of 6,576 | 99.5% |

Time to first token rose from 7.451 s to 7.524 s. The head adds 258.6 MB.

## The gap in LWIE

This section describes the studied revision. The [native module](../apple-m5-pro/qwen3.5/plugin/README.md#multi-token-prediction) has served the mechanism since version 0.3.0-alpha. The [journal entry](../../.agents/investigations/splash-04.md) holds the measurements.

At that revision the compute library already held the whole mechanism. The plugin served none of it by default.

| Piece | State | Where |
| --- | --- | --- |
| Exact multi-row verification, widths 1, 2, 4, 5, 6, 8 | Built by default (`mtp`, `sequences`) | [`spec_q8.metal`](../apple-m5-pro/qwen3.5/compute/src/spec_q8.metal), [`speculate.rs`](../apple-m5-pro/qwen3.5/compute/src/speculate.rs) |
| Prediction head `blk.32`, 15 tensors | Built by default | [`mtp.rs`](../apple-m5-pro/qwen3.5/compute/src/mtp.rs), [`mtp_session.rs`](../apple-m5-pro/qwen3.5/compute/src/mtp_session.rs) |
| Adaptive loop: suffix lookup, head drafts, acceptance estimates, lazy catch-up | Built by default, called from checks and console helpers | `generate_mtp` in `mtp_session.rs` |
| Fixed depth of four with a token callback | Feature `bench-mtp` | [`fixed_mtp.rs`](../apple-m5-pro/qwen3.5/compute/src/fixed_mtp.rs) |
| Sampled verification | Library and checks | [`sample.rs`](../apple-m5-pro/qwen3.5/compute/src/sample.rs), [`sampling_check.rs`](../apple-m5-pro/qwen3.5/compute/src/sampling_check.rs) |
| Plugin request loop | One `model.greedy` call per token | [`plugin/src/metal.rs`](../apple-m5-pro/qwen3.5/plugin/src/metal.rs) |

Under `bench-mtp` the plugin accepts a head only for greedy requests that set `native_timing` and reserve the whole output budget. It rejects every other request, and it bypasses the tool-call parser. The OmniCoder profile samples at temperature 0.6 by default, so an ordinary request can never take the fast path today.

LWIE draws each sampled token from a function of the seed and the position. A verification pass therefore returns exactly the tokens that plain sampled steps return when it scores each row with the same arithmetic. The matrix attention reader rounds queries to FP16, and the device check found a sampled request at 9,313 prompt tokens whose output it changed. At that time only passes used it and plain steps did not. The module gives both the same reader for each position now, the matrix one from 3,000 positions ([ATTN-04](../../.agents/investigations/attn-04.md)). Passes of three rows or more still differ from plain steps there by rounding. Splash needs recursive rejection sampling for the same guarantee, because its draft and target draw independently.

## Hypothesis record, SPLASH-04

| Field | Content |
| --- | --- |
| ID | SPLASH-04 |
| Observation | Fixed-depth MTP generates 2.8× to 3.2× faster in the benchmark build. Standard requests run plain steps. |
| Mechanism | A pass verifies up to eight positions while reading the weights once. Competing explanation for a smaller served gain: sampled text accepts fewer proposals than the greedy code benchmark, and tool-call or thinking text accepts fewer still. |
| Prediction | Served generation with the profile sampler reaches at least 2× plain at 10K on the code prompt. Time to first token grows by at most 2%. Resident memory grows by the head, about 0.26 GB, plus its workspace. |
| Control | Same revision with the head disabled, same profile, same seed. |
| Inputs | The report's 10K code and prose prompts, the conversation replay, one tool-call fixture. Greedy and the profile sampler. 1,024 output tokens. |
| Invariants | **Token IDs and delivered bytes equal to the plain path** for every fixture, greedy and sampled with a fixed seed. Tool-call output equal. Stop, length and cancellation reasons equal. Second request after reset equal to the first. |
| Falsifier | Served sampled generation under 1.5× plain at 10K, or any token difference. |
| Measurement | Eight matched rounds through the public SDK, per AGENTS.md rule 1. Clock from first output to last. Report acceptance per proposer. |
| Decision | Analysis stage. Adopt. This is the first change to build. |

## Implementation plan, SPLASH-04

Each step is one reviewable change. Steps 1 and 2 compile and unit-test on any host. Steps 3 to 6 need the device.

1. **Streaming loop.** `generate_mtp` returns the whole token vector at the end. Give it the callback shape of `fixed::run`: `emit: impl FnMut(u32) -> io::Result<bool>`, called once per verified token, in order, stopping the loop on `false`. Keep the vector-returning function as a wrapper so the existing checks keep their oracle.
2. **One delivery function in the plugin.** The plain loop and the MTP branch each decode, stop and emit. Extract one function that takes a token ID and handles end-of-generation, byte decoding, the `Calls` parser, cancellation and the output count. Both loops call it. This gives tool calls and thinking to the MTP path. Unit-test it with a fake token source.
3. **Load setting in the default build.** Move `mtp_head` out of `bench-mtp`. An empty value serves plain steps. A path loads the head, calls `enable_speculation` and `set_variants(&[DraftVocab::Context(16384)])` as the benchmark build does. Keep `bench-mtp` for the fixed-depth measurement fields only.
4. **Serve every request.** Remove the greedy and `native_timing` requirement. Call `prefill_with_head_as(.., PrefillHead::Auto)`, deliver the first token, then the streaming loop. Sampling: `set_sampling` already runs before the loop. Confirm that `generate_mtp` verifies with the sampler when one is set, as `sampling_check.rs` does, and extend it if the loop assumes greedy agreement.
5. **Reset and capacity.** Call `head.reset(0)` with `model.reset()`. The benchmark build requires `input + max ≤ capacity`. The loop's `room` computation already limits a pass to the remaining capacity, so replace the rejection with the standard `output_budget` result and test the last positions of a full context.
6. **Default.** AGENTS.md rule 1 asks that module defaults reproduce the fastest verified configuration. Once the invariants hold, the [model profile](../../docs/architecture/selection.md) names the head file and the module loads it by default. Decide with the maintainer how the head ships: the [benchmark guide](../../benchmarks/omnicoder-mtp.md) builds `nextn-only.gguf` from `unsloth/Qwen3.5-9B-MTP-GGUF`. The install path must fetch or derive it and pin its digest.
7. **Measured pass costs.** `PASS_COST` and `PLAIN_MS` are constants from one measurement. Time the widths at load, as Splash does for its step classes ([drafts][drafts]), and feed the policy with them. Give this its own hypothesis record. It matters at long context, where the cost ratios differ from 10K.

Tests to write first: a plugin test that the MTP path and the plain path deliver the same bytes and finish reason from a scripted token source, and device checks that compare `generate_mtp` with plain steps for greedy and for a seeded sampler over at least 1,024 tokens.

## SPLASH-06 · A DFlash draft

Splash's fastest drafts are DFlash models: small block-diffusion networks that read the target's hidden states and propose a block of eight tokens per cycle ([models, drafts][drafts], [`DFlashDraft.hpp`][dflash]). Around them Splash builds:

- **Tree verification** of up to 16 rows per pass, spending rows on alternatives where the draft is unsure ([`VerifyBudget.hpp`][budget]).
- **An online acceptance model.** `logit(p) = slope * logit(q) + intercept[position]`, with a prior slope of 0.7, fitted during the request. It chooses how many rows to verify from measured step costs.
- **Prompt-lookup chains** as a free second proposer. LWIE has the same idea in [`propose.rs`](../apple-m5-pro/qwen3.5/compute/src/propose.rs).
- **A narrow draft vocabulary**: the first 95,744 and the last 320 token rows. LWIE's head uses a context vocabulary with a 16,384-row prefix.

A draft for this model family exists: `z-lab/Qwen3.5-9B-DFlash`, about 1 B parameters in BF16, Apache-2.0. Its card reports accepted lengths up to 7.9 tokens on a data-center GPU. Splash ships no Qwen3.5-9B family, so no Apple measurement exists.

| Field | Content |
| --- | --- |
| ID | SPLASH-06 |
| Observation | The head's proposals are accepted 99.5% of the time at depth four on code. LWIE's widest pass holds eight positions at 1.60 plain steps. |
| Mechanism | A block draft fills seven proposals per pass where the head's chained drafts lose accuracy with depth. Competing explanation: the head already fills the profitable widths, and a 1 B draft costs more per cycle than the positions it adds. |
| Prediction | Unknown sign. Ceiling from pass costs: eight tokens for 1.60 steps is 5.0× plain, against 4 to 5 tokens for 1.13 to 1.60 steps today. The draft's own cycle cost comes off that. |
| Invariants | Same as SPLASH-04. Output equals plain steps. |
| Falsifier | The served head's mean accepted length at width eight is above 6, or one draft cycle costs more than 0.5 plain steps. Either leaves under 15% to gain. |
| Measurement | From SPLASH-04's served loop: accepted length per width and head draft cost. Then a prototype timing of one draft cycle. |
| Decision | Analysis stage. Postponed. Costs: about 2 GB resident on a 24 GiB device, a new architecture and kernels, and a fine-tune mismatch, since the draft was trained against base Qwen3.5-9B and OmniCoder is a fine-tune. |

The two parts of Splash's loop worth taking earlier, independent of the draft model, are the measured step costs in step 7 above and the calibrated acceptance model. LWIE's `Acceptance` estimate per proposer plays that role today. Compare the two on recorded traces before changing it.

[drafts]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/models.md#drafts
[dflash]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/DFlashDraft.hpp
[budget]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/VerifyBudget.hpp
