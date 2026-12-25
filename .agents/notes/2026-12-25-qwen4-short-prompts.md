# Read Qwen4 prompts of up to 384 tokens with their own sizes

`Options::few` holds what a prompt of few tokens takes in place of the sizes that were chosen at 2,048 rows: rooms of 8 experts, and a first mix product whose inputs two SIMD groups share. `Options::at` applies it by the length of the prompt, and longer prompts run as before.

The first token comes 10 to 27 ms sooner up to 385 tokens, and the times are in [QWEN4-82](../investigations/qwen4-82.md). `plain_step MODEL prompt` has the arms `few-0`, `few-all`, `parts-N`, `room-N` and `tiles-N`.
