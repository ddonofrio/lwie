# QWEN4-68 · Can the weights of the next product be read while the small kernels before it run?

**Status.** Open · **Stage.** Hypothesis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of one row first · **Opened.** 2026-12-25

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

None yet.

## Next step

Run the program on the Mac mini.
