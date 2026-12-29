# MEM-03 · Read a long prompt in stretches that fit the caches

**Status.** Confirmed · **Stage.** Device test · **Scope.** Qwen3.5 (OmniCoder 9B Q8_0) on Apple M5 Pro, prompts above about 82,000 tokens in a context of 131,072 · **Opened.** 2026-12-28

## Reason

[MEM-02](mem-02.md) puts a prompt's work space in the free end of the K/V caches. At 110,000 tokens the largest pieces no longer fit and LWIE holds 13.69 GiB. llama.cpp holds 12.73 GiB at most in the same phase: one process, sampled every 0.2 s on 2026-12-28. [Issue #262](https://github.com/ddonofrio/lwie/issues/262) gives the goal.

## Explanation

**Mechanism.** The slots after the position that a block reaches are free too, also those that later blocks of the same prompt will write. A prompt split into commands can place the work space of each one after its own last position.

**Implemented form.** [`stretches`](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_space.rs) plans a prompt whose work space no longer fits:

- The first stretch has the blocks of any other prompt, as many as leave room for its pieces: 79,872 positions.
- The later ones have blocks of 1,024 or 512 positions, and their expanded tensors are in parts of at most 33 MiB. A part is some rows of the tensor. The weight kernel starts at its first row and the products take one part at a time.
- Each later stretch is one expansion of the weights, as long as the room allows. Up to 64 MiB may go into a buffer.
- Past about 113,000 tokens the end of the context has no room for a group of blocks. The rest runs one block of 512 at a time, with about 150 to 190 MiB in buffers.

- The full blocks of the later stretches run the kernels of a block of 2,048: attention in registers, four rows of the recurrent state together, and feed-forward results kept in FP16. Those kernels take any number of positions.

At 110,000 tokens there are five stretches and nine expansions instead of seven. A prompt runs whole, as before, when it fits, or when the room of its context ends before half of the prompt. Sessions of several sequences are as before.

**Prediction.** At most 12.65 GiB while 110,000 tokens are read, with the same bits. The prompt may take up to 1% longer. **Falsifier.** A sample above 12.73 GiB, a changed bit, or more than 1%.

**First form, measured on 2026-12-28.** The later stretches ran the general kernels (4cb844ee). Four processes at 110,000 tokens in two mirrored pairs, two visits each, all accepted, replies equal:

| 110,000 tokens | Whole | In stretches | llama.cpp |
| --- | ---: | ---: | ---: |
| Highest memory in the prompt, GiB | 13.74 and 13.67 | 12.61 and 12.50 | 12.73 |
| Prompt, s, second visit | 115.35 and 115.27 | 122.17 and 122.19 | |

The memory holds and the time does not: 6% more. The prompt of 10,000 tokens takes 7.03 s, as before.

**Final form, measured on the same day.** With the kernels of a full block in every stretch (b8ea1ac3), one process with two visits, accepted, replies equal to both forms above:

| 110,000 tokens | Whole | In stretches | llama.cpp |
| --- | ---: | ---: | ---: |
| Highest memory in the prompt, GiB | 13.74 and 13.67 | 12.58 | 12.73 |
| Highest memory in the reply, GiB | 12.42 | 12.34 | 12.63 |
| Prompt, s, both visits | 115.27 to 115.47 | 112.92 and 112.84 | |

The prediction holds, and the prompt is 2.2% faster than whole. A whole prompt without a head reads attention in registers up to position 98,304. The later stretches do it to the end, which may explain the gain; it was not measured apart. The time rests on one process: enough to show no loss, not a figure to publish as a comparison.

## Evidence

- Host tests in `prompt_space.rs`, `prefill.rs` and `native_hybrid.rs`: the plan of each length and what it spills, every position run once, the first stretch equal to the start of the whole prompt, and no tensor across two pieces.
- [Device check](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_space_check.rs) `a_prompt_in_stretches_leaves_the_same_bits`: states, caches, scores and reply against the whole prompt with a buffer of its own, with and without the head, and after a resumed prefix. `a_prompt_near_the_end_of_the_context_leaves_the_same_bits` compares 124,003 tokens, which have every kind of stretch.
- Both device checks pass at b8ea1ac3, with stretches of 1,024, of 512 and of one block at a time.
- **Missing.** The time and memory past 113,000 tokens and with the prediction head.

## History

- 2026-12-28 · Opened and implemented. The first form was 6% slower, the final one is faster than the whole prompt.

## Next step

Time blocks of 1,024 with the full-block kernels on prompts that fit: they need half the work space, and this run suggests that they cost no time.
