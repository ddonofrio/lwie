# MEM-02 · Read a prompt at the unused end of the K/V caches

**Status.** Open · **Stage.** Implemented, device test pending · **Scope.** Qwen3.5 (OmniCoder 9B Q8_0) on Apple M5 Pro · **Opened.** 2026-12-28

## Reason

While LWIE reads a prompt it holds about 1.1 GiB more wired memory than while it answers: 13.40 GiB at 10,000 tokens in [MEM-01](mem-01.md)'s run. [Issue #260](https://github.com/ddonofrio/lwie/issues/260) gives the measurement and the design.

## Explanation

**Cause, read in the code.** A command wires every buffer that it binds, whole. A prompt binds the work space of a block (339 MiB), the FP16 staging (144 MiB) and the memory of blocks that share weight expansions (512 MiB with four blocks). A reply binds none of them.

**Mechanism.** The K/V caches are reserved for the whole context and always wired: sixteen ranges of 2,048 bytes a position. The slots after the prompt's end hold nothing that a step reads before it writes it. The prompt works there.

**Implemented form.** The block layouts keep their own buffers and offsets. Each range that a kernel addresses as one is a piece, and [the placement](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_space.rs) gives each piece the first cache end that holds it whole. The encoder turns a slice of a piece into its place when it binds it. Kernels, operands and order are unchanged, so the bits must be too. What does not fit goes into a buffer, as before. The gate, up and FP16 pieces take 96 MiB, or 49,152 positions, so in a context of 131,072 everything fits up to about 81,790 prompt tokens. Two changes serve the placement: a narrower last block keeps its planes in the pieces of the full block, and the two feed-forward tensors open the bank of shared weights.

**Outside this form.** A session of several sequences prepares its own buffers for joint prompts, as before. The two caches of the prediction head stay unused, so a prompt above 81,790 tokens with a head spills as one without. The copies for prefix reuse keep their buffers.

**Prediction.** The prompt phase holds the memory of the reply and the copies, at most 12.6 GiB at 10,000 and 50,000 tokens without MTP. The first token takes the same time. **Falsifier.** A sample above that with every piece placed, or a slower first token in both processes of a pair.

## Evidence

- [Placement tests](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_space.rs) and the block layout tests in `prefill.rs` run on every platform that builds the module.
- [Device check](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_space_check.rs): the recurrent states, the caches, the scores and the reply with and without the placement, for six prompt lengths, three block counts, with and without the head, and after a resumed prefix. A second check has room for the smaller pieces only.
- **Missing.** Every run on the Mac.

## History

- 2026-12-28 · Opened and implemented.

## Next step

Run the two device checks, then sample the memory at 10,000, 50,000 and 110,000 tokens and time the first token in mirrored pairs. Time six and eight shared blocks at 10,000 and 50,000 tokens: `auto_shared_blocks` holds them to four only to bound this memory.
