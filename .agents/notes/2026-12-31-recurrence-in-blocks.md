# Read prompts with the recurrence in blocks of positions

The recurrence of a prompt block took its positions one after the other. `recurrent_blocks` takes 16 at a time in the matrix units, as the Qwen4 module does ([QWEN4-76](../investigations/qwen4-76.md)). `padded_tail` gives the last block every position before the final one, padded to 64 ([PREFILL-08](../investigations/prefill-08.md)). Both serve by default in sessions of one sequence.

At `99c29267` on the M5 Pro they take 320 ms of GPU time off a prompt of 10,000 tokens and 1,501 off one of 50,000, in the same memory. `recurrent_blocks` brings 289 and 1,447 of them.

Both change the rounding of a prompt, with the maintainer's approval on condition that the output stays right token by token. The state after a prompt is as far from that of plain steps as before in the median layer, and about 9% farther in the worst one. Of 21 greedy replies of 1,024 tokens, 19 are those of the earlier version. The other two leave it where llama.cpp has two tokens 0.0001 and 0.0003 apart. A sampled reply can do the same where two tokens are nearly level.

`recurrent_blocks` needs macOS 27, whose compiler offers the safe math that its kernels ask for. Older systems take the recurrence position by position. The [checks](../../modules/apple-m5-pro/qwen3.5/compute/src/recurrent_blocks_check.rs) compare its kernels with the formulas in FP64 on the inputs of a real prompt.
