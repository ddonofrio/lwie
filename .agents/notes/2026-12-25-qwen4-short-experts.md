# Try products of eight rows for the experts of short Qwen4 prompts

[Issue #183](https://github.com/ddonofrio/lwie/issues/183) asks which form of the routed experts suits a chunk of 32 to 512 rows. An expert gets 4 to 27 rows there, and the kernels compute 16 at a time.

`ExpertForm` has a new part, `eights`, off by default: a tile of at most eight rows runs products of eight rows. `prompt_experts` times it, and `few-32` times the matrix units alone with such products. `chunk_tiles` counts the rows and tiles of a chunk. [QWEN4-81](../investigations/qwen4-81.md) has the count and the hypothesis.
