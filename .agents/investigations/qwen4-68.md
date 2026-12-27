# QWEN4-68 · Can the weights of the next product be read while the small kernels before it run?

**Status.** Rejected · **Stage.** Device test · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1, 2, 4 and 8 rows · **Opened.** 2026-12-25

## Reason

[Issue #54](https://github.com/ddonofrio/lwie/issues/54), the pass of one row, which every cycle pays. It follows [QWEN4-51](qwen4-51.md).

- **Another kernel for the dense products gains little at one row.** In the order of a pass they take 4.79 ms without the mixes and the head, and only reading their bytes takes 4.55. Splash's kernels take 4.81. So at most 0.25 ms are left there.
- **The memory idles for part of the pass.** The design counts 8.5 ms for the bytes of a pass that takes 12.5 ms on the device. Mixes, routes, recurrent steps and attentions run on few cores and read little.
- **The next weights are known.** A product reads the same matrix in every pass.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A product waits for a small kernel, and its weights start to move only then |
| Mechanism | A dispatch beside the small kernel reads the weights of the next product and computes nothing. If a cache between the memory and the GPU holds them, the product finds them there. Competing explanations for no gain: the cache is too small, does not keep what the GPU reads, or the read slows the small kernel |
| Prediction | A span that was just read comes faster than another span of its size, up to some length. A product with part of its weights read ahead ends earlier than one with as much of other weights read |
| Limit of the gain | The arm with the small kernel and the product at once |
| Control | As much of other weights read ahead. The first arm repeated gives the noise |
| Inputs | Random numbers in the shapes of the recurrent in-projection and of a block's output product, 30 matrices of each in a chain |
| Invariants | No kernel, no order of a sum and no bit changes |
| Falsifier | A span read again is no faster than another span at 1 MiB and above, or no share read ahead shortens the chain by more than the noise |
| Measurement | GPU time of one command, 8 rounds in mirrored orders. 64 MiB are read before each command, so that its weights come from memory |
| Decision | If the falsifier holds, the idea closes. If not, a ticket follows, with the read beside the small kernels of a whole pass as its first step |

## Evidence

- [The program](../../modules/apple-m5-pro/qwen4/compute/examples/weights_ahead/run.rs)
- [Commands](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#time-a-change-of-kernel)

A search of Splash at `4250b866` for such a read, by the names of the caches and by "prefetch", found none for weights.

## Results

The Mac mini, 25 December 04:13 UTC, 57bd1362, 8 rounds, GPU time, swap flat. **Alone the falsifier does not hold: weights that the device has just read come faster, and a product gains when they were read beside the small kernel before it. In whole passes the idea [loses at every place](#in-whole-passes).**

### What stays near the GPU

Rates of a span in a chain of up to 32, GB/s. *Again* reads the span a second time at once, *other* reads another span of its size, and *later* reads the span again after that one.

| MiB | Again | Other | Later |
| ---: | ---: | ---: | ---: |
| 0.25 | 129 | 76 | 126 |
| 0.5 | 255 | 140 | 252 |
| 1 | 469 | 209 | 456 |
| 2 | 711 | 244 | 425 |
| 4 | 539 | 256 | 425 |
| 8 | 473 | 278 | 437 |
| 12 | 490 | 285 | 420 |
| 16 | 489 | 283 | 331 |
| 24 | 451 | 293 | 296 |
| 32 | 338 | 298 | 291 |
| 48 | 306 | 295 | 302 |
| 64 | 304 | 301 | 290 |

That is how a cache of 24 to 32 MiB behaves, with about 1.7 times the rate of the memory. Below 1 MiB the start of a dispatch rules the time. Which cache it is has not been looked at.

### Products behind a small kernel

30 products of one row in a chain, each behind a kernel of 6 threadgroups that reads nothing. Milliseconds of the chain. The repeated arm differs by 0.01 at most, and the shares are of the product's own weights.

| Matrix | One small kernel | Nothing ahead | 1/4 | 2/4 | 4/4 | Best gain | Other weights, same share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q5_K 2,048 to 12,288, 17.3 MB | 8 µs | **2.096** | 2.174 | 2.488 | 3.118 | none | |
| | 30 µs | 2.730 | 2.566 | **2.488** | 3.112 | -0.24 | +0.06 |
| | 86 µs | 4.447 | 4.288 | 4.176 | **3.945** | -0.50 | +0.03 |
| Q8_0 4,096 to 2,048, 8.9 MB | 8 µs | 1.210 | **1.056** | 1.197 | 1.563 | -0.15 | +0.03 |
| | 30 µs | 1.847 | 1.683 | 1.574 | **1.564** | -0.28 | +0.08 |
| | 86 µs | 3.566 | 3.407 | 3.298 | **3.220** | -0.35 | +0.02 |

- **It is the weights and not the read.** As many other weights shorten nothing.
- **Too large a share costs time**, because the product waits for the read too. The best share is about what the memory moves while the small kernel runs.
- A product beside the small kernel, without the wait, ends earlier than the product alone: 1.852 against 2.050 ms for the first matrix, 0.982 against 1.163 for the second, at 8 µs. Nothing here explains that. It may be the start of a dispatch behind a wait.

### In whole passes

The engine at 1f658139, trees, 64 passes a visit, four rounds in mirrored order, 25 December 05:32 UTC. A read of the next weights went beside a small kernel at one place of the pass at a time. Milliseconds saved against the pass without it, so a minus is a loss. A star marks places where every round agrees.

| Read ahead | Beside | 1 row | 2 rows | 4 rows | 8 rows |
| --- | --- | ---: | ---: | ---: | ---: |
| The repeated arm | | +0.04 | -0.05* | +0.01 | +0.01 |
| Matrix of a mix's second half, 1.6 MB | First half | -0.15* | -0.34* | -0.26* | -0.18 |
| Input projection, 3 MB | Second half of the mix | -0.14 | -0.17* | -0.26* | -0.23 |
| Input projection, 6 MB | Second half of the mix | -0.49* | -0.57* | -0.63* | -0.66* |
| Output product, 5 MB | Recurrent step or attention | -0.24* | -0.07* | -0.07 | -0.04 |
| Output product, 8.9 MB | Recurrent step or attention | -0.57* | -0.42* | -0.46* | -0.42* |
| Router | Second half of the mix | -0.06* | -0.06* | -0.14 | -0.21 |
| Shared expert | Route | -0.09* | -0.20* | -0.18* | -0.36* |
| Next block's first mix | Route | -0.45* | -0.47* | -0.46* | -0.52* |
| Block 1's mix and 9 MB of its projection | The n-gram stage | -0.02 | -0.05* | -0.03 | +0.01 |

**No place gains at any size, so the idea is out.** A longer read loses more at both places with two lengths. A line through the two lengths of a place at one row reaches zero near 2 MB, so shorter reads could return a few hundredths of a millisecond at best, an estimate from two points. That is under the 0.05 ms that [issue #164](https://github.com/ddonofrio/lwie/issues/164) asks for.

Why the gain does not carry over is not measured. The small kernels of a pass probably leave the memory and the cores less free than the sum of the bytes suggests. The kernel of the test read nothing.

## Next step

None. The trial is in the history of pull request #154 at 1f658139 (`src/weights_ahead.rs`, `verify_pass ahead`).
