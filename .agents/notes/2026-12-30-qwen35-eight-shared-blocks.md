# Share weights between eight blocks in prompts of 10,000 to 50,000 tokens

## Problem

Blocks of a Qwen3.5 prompt share one FP16 expansion of the weights. Four blocks shared it below 90,000 tokens, or three beside the prediction head and three prefix copies, only to bound the memory. Since [MEM-02](../investigations/mem-02.md) that memory lies in the free end of the K/V caches.

## Change

- The engine selects eight blocks for prompts of 10,000 to 50,000 tokens ([prefill.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs)).
- It keeps the earlier count where one of these holds ([prompt_space.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_space.rs)):
  - The session holds the prediction head and three prefix copies.
  - The session has several sequences, whose prompts do not work in the caches.
  - The prompt would run in stretches with either count. Stretches have narrower blocks, which were not timed here.
- If the memory of eight does not fit in the working set, the prompt takes the earlier count. Before, a count that did not fit left every block to expand its own weights.
- `prefill_shared_blocks` still fixes the count.

## Validation

On the M5 Pro, with the head: 80.7 ms less at 10,000 tokens (1.1%) and 210.9 ms less at 50,000 (0.5%), equal bits in state and outputs, and 129 and 271 MB more at the peak in contexts just above the prompt ([issue #264](https://github.com/ddonofrio/lwie/issues/264#issuecomment-8206425112), [review](https://github.com/ddonofrio/lwie/issues/264#issuecomment-8206568111)). Those runs fixed the count. The selection has host tests, which ran on Linux in a copy of the crate and pass on the M5 Pro at `f557714d`. There the engine's own choice takes the memory of eight blocks at 10,000 and 50,000 tokens, with equal state and outputs, and the checks of stretches pass ([results](https://github.com/ddonofrio/lwie/issues/264#issuecomment-8212419062)).

## Open

The peak in the default context, and one run at 100,000 tokens.
