# Set the block width in the prompt checks through the engine

Four device checks of the Qwen3.5 prompt path failed because they chose the width of a block with an environment variable that nothing reads. They now call `set_prefill_width`, as do two checks that passed without testing the widths they name.

`blocked_prefill_feeds_the_head_without_changing_the_trunk` now also takes a prompt of 2,900 IDs. With FP16 operands, the blocks keep the hidden rows that they hand to the head, and plain steps of the head write its cache again from the same rows. The two have to agree within 5%. This separates an error of the head from the rounding of the trunk that it reads.

Release builds do not change: the copy of those rows exists in tests only. The checks compile for Apple silicon and have not run on a device. [PREFILL-07](../investigations/prefill-07.md) has the causes, [issue 134](https://github.com/ddonofrio/lwie/issues/134) the list.
