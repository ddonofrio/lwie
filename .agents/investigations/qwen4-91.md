# QWEN4-91 · What keeps the router of a Qwen4 prompt from the rate of the matrix units?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #211](https://github.com/ddonofrio/lwie/issues/211), after [QWEN4-77](qwen4-77.md). The router takes 0.92 s of a prompt of 99,000 tokens with `router_shared`. Its three products need about 0.5 s at the measured peak of the units ([QWEN4-74](qwen4-74.md)), and Splash's kernel takes 0.53 s at most in another session.

## The count beside Splash

For one block and one chunk of 2,048 rows, 256 experts and 2,048 inputs. Counted from the code: [router.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/router.metal), and Splash at `4250b866`, `runtime/metal/kernels/shared/gguf_float.metal:219-345`, `runtime/metal/abi/Gguf.h:339-343` and `runtime/ops/LinearGguf.cpp:1066-1090`.

| | `router_shared` | Splash | `staged-48-1-batch-32-gather`, the dense form, over this shape |
| --- | ---: | ---: | ---: |
| Threadgroups, SIMD groups in each | 256, 4 | 256, 4 | 344, 1 |
| A run: rows, experts, inputs | 16, 32, 32 | 16, 32, 32 | 48, 32, 32 |
| Runs for each batch of inputs | 3 | 3 | 1 |
| Runs in all | 196,608 | 196,608 | 22,016 |
| Barriers in a threadgroup while it multiplies | 64 | 64 | 64, of one SIMD group |
| Weights staged for a batch | 4 KB | 6 KB | 2 KB |
| Threadgroup memory | 8 KB | 12 KB | 4 KB |
| Bytes of a row value that a tile reads | 4 | 2 | 2 |
| Rows that all tiles read | 134 MB | 67 MB | 67 MB |
| A pass before it, over the rows | reads 17 MB, writes 17 MB | none | none |
| Order of the threadgroups | all rows for 32 experts, then the next 32 experts | the eight tiles of experts of the same rows side by side | two tiles of rows for all experts, then the next two |

- **The products are the same work in the same shape.** Runs, barriers and threadgroups agree, so the cause is not there.
- **The way of the rows is not.** LWIE reads twice the bytes, writes them once before, and returns to a row only after 32 threadgroups. Splash keeps the tiles of experts on the first axis of the grid for the M5 (`runtime/ops/KernelCalibration.hpp:755-783`). Its comment there gives 53% to 64% less time at 1,024 and 2,048 rows to the order that finds the rows in the cache, on a 10-core M4. There that is the other axis, because the M4 walks a grid in another way. So `router_near` has to be timed here.
- **The bytes are enough to explain the gap** (*arithmetic*). The stage takes 0.476 ms for each block and chunk, and the products 0.26 ms at the peak. If no cache helped, 168 MB in 0.476 ms would be 353 GB a second, more than the 307 of the memory. So caches already serve a part, and the memory can still be what the units wait for.
- **LWIE's own dense products keep to the rows too.** They take two tiles of rows over all outputs before the next two (`WALK 2` in `staged.metal`). Only the router does not.

## Explanation

| Field | Record |
| --- | --- |
| Mechanism | The units wait for the rows. Competing explanations: the price of a run, which three short runs for a batch pay three times, and the sums that begin again every 64 inputs |
| Forms | `router_near`: the eight tiles of the same rows side by side. `router_direct`: a tile splits its rows into threadgroup memory, and the pass before it is gone. `router_joined`: one run over 64 inputs for both products with a small part. `router_rounded`: the rows in one FP16 value and two products |
| Prediction | `router_near` with `router_direct` takes 0.1 to 0.35 s off the stage at 99,000 tokens, an estimate. `router_joined` gains only if a run has a price of its own |
| Control | `router_shared` in the same process, in mirrored order |
| Invariants | `router_near` and `router_direct` change no bit. `router_joined` is as near to sums in f64, and its bits may differ on the device, because the units add 64 inputs in one run. `router_rounded` rounds the rows to 11 bits, three more than Splash's BF16 |
| Falsifier | No form that keeps the bits takes 0.1 s off the stage at 99,000 tokens |
| Decision | A form with the same bits goes on where the stage is faster and whole prompts are not slower. `router_rounded` needs the fidelity gates and a gain in whole prompts too |
| Condition | [The fan at its maximum](https://github.com/ddonofrio/lwie/pull/212) and an accepted verdict |

One SIMD group with 48 rows for each run is `router_staged`, which lost from 1,025 tokens on in [QWEN4-77](qwen4-77.md), so no form with more rows was written. More experts in a threadgroup need more threadgroup memory and read the rows from the same places as `router_near`.

## Evidence

In the emulation of the device, against sums in f64 over made weights with one large channel, 130 rows, as a part of the sum of sizes:

| Form | Mean error | Largest |
| --- | ---: | ---: |
| `router_shared`, alone and with every mix of `router_near`, `router_direct` and `router_joined` | 9.93e-9 | 2.19e-7 |
| `router_rounded`, with every mix of `router_near` and `router_direct` | 1.25e-5 | 1.71e-4 |

- The test asks for equal bits with every mix of `router_near` and `router_direct`, and has them.
- On the small model every form takes experts that are among the best of the reference, and its rows stay within the limit of the other forms.

On the Mac mini at `0cdc4cdc`, 2026-12-26, with the fan at its maximum and every run accepted ([the report](../../benchmarks/results/qwen4-prompt-products/README.md#rows-that-stay-near-the-matrix-units) has every table):

- **The way of the rows was the cause of a part.** `router_near` alone takes the stage from 294 to 257 ms at 32,000 tokens, `router_direct` alone to 250 and both to 237. At 99,000 tokens it goes from 0.91 to 0.73 s. That is 0.17 s, inside the prediction.
- **Whole prompts follow.** The first token comes 2.1 ms earlier at 1,025 tokens, 8.9 at 4,000 and 49 at 32,000, medians of the pairs.
- **A run has no price of its own that `router_joined` could save.** With it the stage goes back to 290 ms. Why a run over 64 inputs costs more than two over 32 is not known.
- **Bits and errors on the device.** `router_near` and `router_direct` give equal bits. Every form that keeps the rows has a mean error of 9.27e-9 and a largest one of 1.93e-7. `router_rounded` has 1.25e-5 and 1.71e-4, and 11 of 4,992 rows of a real prompt take other experts.
- **The rest.** 0.73 s against 0.5 at the peak of the units. Without the small part of the rows the stage is 12% shorter, so a third of the products costs less than its share.

## History

- 2026-12-25 · Opened with the count and the four forms, all off, before any run on the Mac.
- 2026-12-26 · Timed. `router_near` and `router_direct` win and are now a part of `router_shared`. `router_joined` lost, and `router_staged` of [QWEN4-77](qwen4-77.md) wins at no length, so both left the code, and `router_rounded` did too, because it has not run the fidelity gates. Commit `0cdc4cdc` has them.
- 2026-12-27 · The reduced kernel passes the device tests and keeps its stage of 239 ms. 257 and 449 tokens are level over 24 pairs in four processes, so it runs at every length.
- 2026-12-29 · `router_rounded` is back as a form that is off, on top of the reduced kernel, for its fidelity runs. [The rule](../../benchmarks/results/qwen4-long-context/README.md#state_joined-after-8000-tokens-and-router_rounded) stands before them. No run yet.

## Next step

The fidelity runs of `router_rounded`, and then the time of whole prompts ([issue #240](https://github.com/ddonofrio/lwie/issues/240)). It could save about 0.2% of a long prompt.
