# Read fewer scores to choose the blocks of a long Qwen4 prompt

Past 2,051 tokens each row of a prompt attends to its best 512 blocks of four tokens. `Forms::SIFTED_BLOCKS`, on by default, finds the same blocks with fewer reads. The first token comes 0.9% sooner at 32,000 tokens and 2.6% sooner at 99,000, with the same bits and the same memory. [QWEN4-95](../investigations/qwen4-95.md) has the times.

- The near scores come from FP16 queries, eight rows to a product. They leave 30 of 8,192 blocks open where BF16 left 220.
- The choice reads the highest near score of each eight blocks first, and then only the eights that can hold a chosen block.
- Passes of a reply keep `Scoring::Near` and its limits.
- A missing wait between SIMD groups made the first version choose other blocks now and then. The tests on the device did not show it, and the margins of repeated prompts did. The emulator of the Mac code now has `EMU_APART`, which shows it at once.
