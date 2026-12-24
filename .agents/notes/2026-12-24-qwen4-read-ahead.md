# Read Qwen4 experts before a block asks for them

[Issue #107](https://github.com/ddonofrio/lwie/issues/107) asked for guesses of the next missing experts, read while the device computes. [The guide](../../modules/apple-m5-pro/qwen4/read-ahead.md) describes the result and [QWEN4-49](../investigations/qwen4-49.md) the plan of the runs. It is off by default until a run on the Mac says where it pays.

## Choices

- **Rooms in place of slots.** The issue puts a guess into the coldest slot and names it in the table. A table entry written during a pass could make device and host disagree about what is missing, and the eviction could take an expert that a running block uses. Here a guess waits in the staging memory and arrives as an expert that has just been read. No kernel changes, a wrong guess evicts nothing, and replacement is the same with and without read-ahead. The rooms cost slots, which the plan of the runs measures apart.
- **One rule for the device and the count.** The same planner chooses the reads of a pass and replays recorded passes, so a rule is timed exactly as it was counted.
- **Four sources of information, one switch each.** The two routers, their agreement, the draft's chances and the recent misses can be combined, and the count decides which combination is timed.
- **Ties go to the lower expert** in the offline ranking too, as in the kernels.

## Validation and open work

The rules, the rooms and the priority of needed reads are tested on Linux. The kernels ran there as C++ on a CPU, together with the host, and a small model gave the same bits with five rules as without. No Mac has run it.
