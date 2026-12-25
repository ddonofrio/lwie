# Leave products of eight rows out of short Qwen4 prompts

[Issue #183](https://github.com/ddonofrio/lwie/issues/183) asks which form of the routed experts suits a chunk of 32 to 512 rows. An expert gets 4 to 27 rows there, and the kernels compute 16 at a time.

Products of eight rows were written and lose at every size: the matrix units of the M5 Pro take as long for eight rows as for 16. The kernels did not enter `main`. [QWEN4-81](../investigations/qwen4-81.md) has the count and the times.

`prompt_experts` keeps `few-32`, which times the matrix units alone with such products, and `chunk_tiles` counts the rows and tiles of a chunk.
