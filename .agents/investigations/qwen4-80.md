# QWEN4-80 · Do the kernels of a Qwen4 prompt outside the matrix units run beside the products of another chunk?

**Status.** Open · **Stage.** Prototype · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #178](https://github.com/ddonofrio/lwie/issues/178). A command runs for 99.9% of a prompt, but about a fifth of that time goes to kernels that do not multiply in the matrix units: the chain of the recurrent state and the norms of the mixes. Two chunks of a group could share the device, one with such a kernel and the other with a product.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 4,000 tokens the chain takes 177 ms and the norms 89 of about 1,900 |
| Mechanism | The chain computes in the ALUs and a product in the matrix units, so a core with threads of both does more in the same time |
| Competing explanations | A dispatch keeps the next one out until its last threadgroup has a core, so both orders without a barrier gain only at the tails. Or both wait for the same memory, and then nothing gains |
| Prediction | At least one pair without a barrier takes 15% less than with one |
| Control | The same two kernels with a barrier between them, in the same process, and each alone. The larger one alone is the least that a pair can take |
| Inputs | The first recurrent block of the real model over two chunks of a real text, 2,048 rows each |
| Falsifier, from the issue | No pair without a barrier takes at least 15% less than with one. Then the order of a group stays as it is |
| Decision | Only if the test holds, the order of a group is written: chunk *c* in block *b* beside chunk *c* - 1 in block *b* + 1 |

**Why a third order.** A core runs 512 threads at once, two threadgroups of 256. The chain has 128 such threadgroups, eight for each core, so as one dispatch it can fill every core and keep a product out. In the order `Turns` it goes in eight slices of one threadgroup for each core, with a slice of the product after each. So a gain that only the place on the cores hides would show there. The routed experts cannot be cut, because the device finds their threadgroups. They come whole after the first slice.

## Evidence

- Program: `plain_step MODEL beside TEXT`, [beside.rs](../../modules/apple-m5-pro/qwen4/compute/src/engine/device/prompt/beside.rs). It pairs the chain and the norm of a mix with the input projection and with the first product of the routed experts, in six orders
- It runs in the emulation of the device, which gives no times
- On the Mac mini, commit `3064ffbc`, 2026-12-25, 12 rounds. Medians in ms of the first run, and the second one saves the same within 0.4 points:

| Kernel, product | Kernel | Product | Barrier | Kernel first | Product first | Eight slices | Best saves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chain, routed experts | 3.038 | 2.800 | 5.856 | 4.868 | 5.876 | 6.047 | 16.9% |
| Chain, input projection | 3.038 | 5.700 | 8.751 | 7.716 | 8.676 | 8.457 | 11.8% |
| Norm, routed experts | 0.717 | 2.806 | 3.506 | 3.504 | 3.461 | 3.476 | 1.3% |
| Norm, input projection | 0.714 | 5.707 | 6.421 | 6.433 | 6.371 | 6.910 | 0.8% |

- So the prediction holds for one pair. The gain is about 1.0 ms for each chain with either product, and only with the chain first. That fits a chain that leaves threads of the cores free in its last part, and not one that hides behind a product. The program now also times the chain with 16 to 112 of its 128 threadgroups, which shows how many a core runs at once
- `Forms::OVERLAP` gives every chain such a product. In the emulation it changes no bit in groups of one, two and three chunks, with two forms of the state, at the start of a session and after other tokens
- **Missing.** The time of a whole prompt with it.

## History

- 2026-12-25 · Opened before the first run. The issue asks for the new order of a group before the test. The test comes first here, because it can make that order useless.
- 2026-12-25 · The test held on the Mac mini. The order of the issue put the chunk before in the next block. The one written keeps the chunks of a group in one block, because the input products of the next chunk need no state of this one. So the routed experts still run over a whole group, and no expert waits in its room for two blocks.

## Next step

Time whole prompts of 4,000 and 32,000 tokens with `+overlap`, also with the other forms of the state. By arithmetic, 30 recurrent blocks and two chunks at 1 ms are 60 ms at 4,000 tokens.
